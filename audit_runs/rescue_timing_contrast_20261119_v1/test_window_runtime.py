"""CPU integration tests for frozen-scene local budget interventions."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from budget_controller import WindowBudgetController
from common import budget_for

ROOT = Path(__file__).resolve().parent


def window(start=2, width=2, *, case_id=11, scene_id=0, control_index=0):
    return dict(kind='window', arm='window165', start=start, width=width,
                name=f'window_{start}_{width}', case_id=case_id, scene_id=scene_id,
                source_control_case_id=control_index, control_index=control_index, source_canonical_scene_id=scene_id)


def load_cpu_runtime(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'torch': ModuleType('torch'), 'numpy': ModuleType('numpy')}):
        spec.loader.exec_module(module)
    return module


adapter = load_cpu_runtime('window_adapter_under_test', 'sr_adapter.py')
Router = load_cpu_runtime('window_router_under_test', 'budget_router.py').Router


def router(spec):
    value = Router.__new__(Router)
    value.warming = False
    value.bank = {b: {'mask_sha256': str(b)} for b in (97, 165)}
    value.executed = []

    def graph(budget):
        def run(*args):
            value.executed.append(budget)
            return budget
        return run

    value.loops = {b: graph(b) for b in (97, 165)}
    value.reset(spec)
    return value


def control_plans(length=8):
    return {'plans': [dict(budget=97, input_sha256=f'input{i}', action_sha256=f'action{i}',
                           stage_observation_sha256=f'physics{i}') for i in range(length)],
            'replans': length, 'steps': length * 8, 'success': False}


class WindowRoutingTests(unittest.TestCase):
    def test_window_boundaries_first165_and_multiple_high_plans(self):
        for start in (0, 1, 3):
            for width in (1, 2, 4):
                with self.subTest(start=start, width=width):
                    spec = window(start, width)
                    c, r = adapter.make_controller(spec), router(spec)
                    expected = [165 if start <= i < start + width else 97 for i in range(9)]
                    for i, budget in enumerate(expected):
                        self.assertEqual(budget_for(spec, i), budget)
                        r.prepare_decision(i, c.decide(i))
                        self.assertEqual(r(), budget)
                    self.assertEqual(r.executed, expected)
                    self.assertEqual(r.high_plans, width)
                    self.assertIsNone(r.pending_decision)

    def test_controller_rejects_physics_invalid_windows_and_nonsequential_indices(self):
        c = WindowBudgetController(window(0, 4))
        with self.assertRaises(TypeError):
            c.decide({'physical': 'state'}, 0)
        self.assertEqual(c.decide(0)['budget'], 165)
        for invalid in (True, 1.0, 0, 2):
            with self.assertRaises(ValueError):
                c.decide(invalid)
        c.reset()
        self.assertEqual(c.decide(0)['budget'], 165)
        for invalid in (dict(window(), kind='adaptive'), dict(window(), arm='fixed97'),
                        dict(window(), start=-1), dict(window(), start=True),
                        dict(window(), width=0), dict(window(), width=3), dict(window(), width=2.), 'window165'):
            with self.assertRaises(ValueError):
                WindowBudgetController(invalid)

    def test_spec_and_decision_are_copied_and_forged_decisions_are_rejected(self):
        spec = window(0, 2)
        c, r = WindowBudgetController(spec), router(spec)
        spec['start'] = 9
        d = c.decide(0)
        for invalid in (dict(d, budget=97), dict(d, arm='fixed97'),
                        dict(d, diagnostic_state_used_for_decision=True), dict(d, plan_index=True),
                        dict(d, window_start0=1), dict(d, window_width=4),
                        dict(d, decision_input='physics')):
            with self.assertRaises(AssertionError):
                r.prepare_decision(0, invalid)
        r.prepare_decision(0, d)
        d['budget'] = 97
        self.assertEqual(r.pending_decision['decision']['budget'], 165)
        with self.assertRaises(AssertionError):
            r.prepare_decision(0, d)
        self.assertEqual(r(), 165)
        with self.assertRaises(AssertionError):
            r()

    def test_warmup_consumes_neither_plan0_nor_midwindow_decision(self):
        spec = window(0, 4)
        c, r = WindowBudgetController(spec), router(spec)
        for i in range(4):
            r.prepare_decision(i, c.decide(i))
            before = copy.deepcopy((r.pending_decision, r.plan_index, r.high_plans, r.last, c.plan_index))
            r.warm = lambda args: ('warm', args)
            r.warming = True
            self.assertEqual(r('input'), ('warm', ('input',)))
            self.assertEqual((r.pending_decision, r.plan_index, r.high_plans, r.last, c.plan_index), before)
            self.assertEqual(r.executed, [165] * i)
            r.warming = False
            self.assertEqual(r(), 165)

    def test_graph_warmup_and_masks_preserved(self):
        def warm_ast(path):
            tree = ast.parse(path.read_text())
            cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'Router')
            return ast.dump(next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == 'warm'))
        parent = ROOT.parent / 'cross_task_budget_pilot_20261119_v1'
        self.assertEqual(warm_ast(ROOT / 'budget_router.py'), warm_ast(parent / 'budget_router.py'))
        self.assertEqual((ROOT / 'SCHEDULES.json').read_bytes(), (parent / 'SCHEDULES.json').read_bytes())


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.control = control_plans()

    def check(self, i, budget=97, intervened=False, **changes):
        values = dict(input_hash=f'input{i}', action_hash=f'action{i}', stage_hash=f'physics{i}')
        values.update(changes)
        return adapter.verify_control_prefix(self.control, intervened, i, budget, **values)

    def test_low_prefix_requires_exact_input_action_and_physics(self):
        for i in range(4):
            self.assertEqual(self.check(i), dict(prefix_checked=True, prefix_matches_control97=True,
                                                 prefix_action_checked=True))
            for field in ('input_hash', 'action_hash', 'stage_hash'):
                with self.assertRaises(AssertionError):
                    self.check(i, **{field: 'changed'})

    def test_first_high_checks_its_current_input_physics_but_allows_action_change(self):
        for start in (0, 3):
            d = self.check(start, 165, action_hash='high action')
            self.assertTrue(d['prefix_checked'])
            self.assertFalse(d['prefix_action_checked'])
            for field in ('input_hash', 'stage_hash'):
                with self.assertRaises(AssertionError):
                    self.check(start, 165, **{field: 'changed'})

    def test_after_first_high_including_return_to97_no_longer_enforces_control(self):
        for i, budget in ((1, 165), (4, 97), (100, 97)):
            d = self.check(i, budget, True, input_hash='new', action_hash='new', stage_hash='new')
            self.assertFalse(d['prefix_checked'])
            self.assertFalse(d['prefix_action_checked'])
            self.assertIsNone(d['prefix_matches_control97'])
        with self.assertRaisesRegex(AssertionError, 'Baseline ended'):
            self.check(8)

    def test_first_divergence_is_observed_and_can_be_action_only(self):
        self.assertIsNone(adapter.control_divergence(self.control, 0, 'input0', 'action0', 'physics0'))
        self.assertEqual(adapter.control_divergence(self.control, 0, 'input0', 'high', 'physics0'),
                         dict(plan_index0=0, fields=['action_sha256'], control_available=True))
        self.assertEqual(adapter.control_divergence(self.control, 9, 'new', 'new', 'new'),
                         dict(plan_index0=9, fields=['control_episode_ended'], control_available=False))

    def test_snapshot_is_frozen_finite_and_hash_is_canonical(self):
        original = {'robot': {'joints': [0.]}}
        frozen = adapter.json_snapshot(original)
        digest = adapter.json_sha(frozen)
        original['robot']['joints'][0] = .3
        self.assertEqual(adapter.json_sha(frozen), digest)
        self.assertNotEqual(adapter.json_sha(original), digest)
        self.assertEqual(adapter.json_sha({'a': 1, 'b': 2}), adapter.json_sha({'b': 2, 'a': 1}))
        with self.assertRaises(ValueError):
            adapter.json_snapshot({'bad': float('nan')})


class FrozenSceneTests(unittest.TestCase):
    def run_scene(self, task, *, mutate=None, no_existing=False, missing_control=False, bad_rng=False):
        scene = 1 if task == 'press_stapler' else 0
        spec = window(0, 4, case_id=11, scene_id=scene, control_index=scene * 2)

        class Array:
            def tobytes(self):
                return b'unchanged_rgb_and_proprio'

        observation = {'observation': {name: {'rgb': Array()}
                                      for name in ('head_camera', 'left_camera', 'right_camera')},
                       'joint_action': {'vector': Array()}}
        env = SimpleNamespace(get_obs=lambda: observation,
                              scene=SimpleNamespace(get_all_actors=lambda: []), joint_angle=0.)
        instances = []

        class Observer:
            def __init__(self, task):
                self.task = task
                self.resets = self.observations = 0
                instances.append(self)

            def reset(self):
                self.resets += 1
                self.observations = 0

            def observe(self, env):
                self.observations += 1
                return {'task': self.task, 'articulations': {'switch': {'qpos': [env.joint_angle]}}}

        observer_module = ModuleType('stage_observer')
        observer_module.StageObserver = Observer
        physics = {'task': task, 'articulations': {'switch': {'qpos': [0.]}}}
        digest = hashlib.sha256(Array().tobytes()).hexdigest()
        existing = dict(task=task, episode_id=scene, scene_seed=42, instruction='same instruction',
                        manifest_sha256='old_parent_manifest', actors=[], actors_sha256=adapter.json_sha([]),
                        hashes={key: digest for key in ('head_camera', 'left_camera', 'right_camera', 'proprio')},
                        initial_physics=physics, initial_physics_sha256=adapter.json_sha(physics),
                        setup_rng={'setup': [1]}, rollout_rng={'rollout': [2]}, episode_info={'old': True})
        model = SimpleNamespace(_sr_router=router(spec))
        restored, writes = [], []
        with tempfile.TemporaryDirectory(prefix='rescue_cpu_pair_') as tmp, ExitStack() as stack:
            tmp = Path(tmp)
            pair = tmp / 'pair.json'
            pair.write_text(json.dumps(existing))
            immutable_bytes = pair.read_bytes()

            def write(path, value):
                writes.append(path)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value))

            control = None if missing_control else dict(episode_id=scene * 2, canonical_scene_id=scene,
                scene_seed=42, case={'arm': 'fixed97'}, pair_sha256='pairhash')
            replacements = dict(ROOT=tmp, case=lambda task, index: copy.deepcopy(spec),
                                pair_path=lambda task, index: pair, sha=lambda path: 'pairhash',
                                capture_rng=lambda: {'wrong': True} if bad_rng else {'rollout': [2]},
                                restore_rng=lambda rng: restored.append(rng), write=write,
                                np=SimpleNamespace(ascontiguousarray=lambda value: value),
                                load_control_episode=lambda task, index: control)
            for name, value in replacements.items():
                stack.enter_context(patch.object(adapter, name, value))
            stack.enter_context(patch.dict(sys.modules, {'stage_observer': observer_module}))
            stack.enter_context(patch.dict(os.environ, SR_TASK=task, SR_OUTPUT=str(tmp)))
            stack.enter_context(patch('builtins.print'))
            supplied = None if no_existing else copy.deepcopy(existing)
            if mutate:
                mutate(supplied)
            if no_existing or mutate or missing_control or bad_rng:
                with self.assertRaises(AssertionError):
                    adapter.check_scene(env, 'same instruction', 42, 11, {'old': True},
                                        {'setup': [1]}, supplied, model)
            else:
                for _ in range(2):
                    adapter.check_scene(env, 'same instruction', 42, 11, {'old': True},
                                        {'setup': [1]}, supplied, model)
                    self.assertEqual(model._sr_controller.decide(0)['budget'], 165)
                    self.assertEqual(instances[-1].resets, 1)
                    self.assertEqual(instances[-1].observations, 0, 'Initial read must not consume plan0')
                self.assertEqual(len(restored), 2)
            self.assertEqual(pair.read_bytes(), immutable_bytes)
            self.assertNotIn(pair, writes)

    def test_existing_canonical_reused_on_every_restart_without_new_admission(self):
        for task in adapter.AUDITED_TASKS:
            self.run_scene(task)

    def test_absent_canonical_or_control_cannot_admit_or_roll_out(self):
        self.run_scene('handover_block', no_existing=True)
        self.run_scene('handover_block', missing_control=True)

    def test_canonical_images_actors_joints_instruction_seed_info_and_rng_are_exact(self):
        changes = [lambda p: p['hashes'].update(head_camera='changed'),
                   lambda p: p['actors'].append({'changed': True}),
                   lambda p: p.update(instruction='new'), lambda p: p.update(scene_seed=43),
                   lambda p: p.update(episode_info={}), lambda p: p.update(setup_rng={})]
        for mutate in changes:
            self.run_scene('handover_block', mutate=mutate)
        self.run_scene('handover_block', bad_rng=True)


class StepHookTests(unittest.TestCase):
    def test_observer_runs_only_at_replans_and_cannot_change_window(self):
        spec = window(2, 2)
        observed, packages = [], []
        policy = SimpleNamespace(pending_actions=[], planning_calls=0, _sr_stage_package=None,
                                 _sr_case=spec, _sr_controller=WindowBudgetController(spec),
                                 _sr_router=router(spec))

        def observe(env):
            observed.append(env)
            return {'untrusted_diagnostic_budget': 165, 'joint': len(observed) * .1}

        policy._sr_observer = SimpleNamespace(observe=observe)

        def native_step(env, observation):
            if policy.pending_actions:
                policy.pending_actions.pop()
                return 'cached_action'
            packages.append(copy.deepcopy(policy._sr_stage_package))
            result = policy._sr_router()
            policy._sr_stage_package = None
            policy.planning_calls += 1
            policy.pending_actions.append('cached_action')
            return result

        policy.step = native_step
        adapter.install_stage_step(policy)
        env = SimpleNamespace(robot=SimpleNamespace(get_left_arm_real_jointState=lambda: [0.] * 7,
            get_right_arm_real_jointState=lambda: [0.] * 7))
        expected = [97, 97, 165, 165, 97]
        for budget in expected:
            self.assertEqual(policy.step(env, 'observation'), budget)
            self.assertEqual(policy.step(env, None), 'cached_action')
        self.assertEqual(len(observed), len(expected))
        self.assertEqual([p['decision']['budget'] for p in packages], expected)
        self.assertTrue(all(p['selector_ms'] == p['controller_ms'] for p in packages))


class EpisodeRecordTests(unittest.TestCase):
    def record(self, *, start=1, width=4, length=3, success=False, steps=None):
        spec = window(start, width)
        control = control_plans(3)
        plans, intervened = [], False
        for i in range(length):
            budget = budget_for(spec, i)
            action = f'action{i}' if budget == 97 else f'high{i}'
            row = dict(budget=budget, input_sha256=f'input{i}', action_sha256=action,
                       stage_observation_sha256=f'physics{i}', diagnostic_state_used_for_decision=False)
            row.update(adapter.verify_control_prefix(control, intervened, i, budget,
                       row['input_sha256'], action, row['stage_observation_sha256']))
            row.update({key: 1. for key in ('wall_ms', 'selector_ms', 'observer_ms', 'controller_ms',
                                          'selection_and_model_ms', 'diagnostic_io_ms', 'warmup_ms')})
            plans.append(row)
            intervened |= budget == 165
        divergence = next((d for i, p in enumerate(plans) if (d := adapter.control_divergence(
                          control, i, p['input_sha256'], p['action_sha256'],
                          p['stage_observation_sha256'])) is not None), None)
        model = SimpleNamespace(_sr_episode=11, _sr_case=spec, _sr_plans=plans, planning_calls=length,
                                _sr_router=SimpleNamespace(pending_decision=None), _sr_stage_package=None,
                                _sr_control97=control, _sr_first_divergence=divergence,
                                _sr_scene_state={}, _sr_runtime_files={}, _sr_started=0.)
        env = SimpleNamespace(take_action_cnt=length * 8 if steps is None else steps, step_lim=24)
        records = []
        analyze = ModuleType('analyze')
        analyze.analyze = lambda: None
        with patch.dict(os.environ, SR_TASK='turn_switch', SR_OUTPUT='/tmp/rescue_test'), \
             patch.dict(sys.modules, {'analyze': analyze}), \
             patch.object(adapter, 'metadata', lambda method: {'method': method}), \
             patch.object(adapter, 'pair_path', lambda *args: Path('/tmp/frozen_pair.json')), \
             patch.object(adapter, 'episode_path', lambda *args: Path('/tmp/window_episode.json')), \
             patch.object(adapter, 'sha', lambda path: 'digest'), \
             patch.object(adapter, 'write', lambda path, record: records.append(record)), \
             patch('builtins.print'):
            adapter.record_episode(env, success, 42, model)
        return records[0]

    def test_record_distinguishes_requested_window_from_executed_truncated_window(self):
        record = self.record()
        self.assertEqual(record['requested_window'], dict(start=1, width=4, end_exclusive=5))
        self.assertEqual(record['executed_high_plan_indices0'], [1, 2])
        self.assertEqual(record['incremental_calls_over97_same_length'], 136)
        self.assertEqual(record['first_divergence'],
                         dict(plan_index0=1, fields=['action_sha256'], control_available=True))
        self.assertEqual(len(record['plans']), 3)

    def test_unexecuted_window_requires_exact_baseline_terminal_outcome(self):
        record = self.record(start=8)
        self.assertEqual(record['executed_high_plan_indices0'], [])
        self.assertEqual(record['incremental_calls_over97_same_length'], 0)
        self.assertIsNone(record['first_divergence'])
        for changes in ({'success': True}, {'length': 2}, {'steps': 23}):
            with self.assertRaisesRegex(AssertionError, 'Unintervened trajectory'):
                self.record(start=8, **changes)


if __name__ == '__main__':
    unittest.main()
