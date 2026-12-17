"""CPU-only routing, pairing and diagnostic-isolation integration tests."""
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

from budget_controller import BUDGETS, StaticBudgetController

ROOT = Path(__file__).resolve().parent


def load_cpu_runtime(name, filename):
    common = ModuleType('common')
    common.ROOT = ROOT
    for key in ('write', 'sha', 'case', 'metadata', 'pair_path', 'episode_path',
                'canonical_pair', 'load_control_episode'):
        setattr(common, key, lambda *args, **kwargs: None)
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'torch': ModuleType('torch'),
                                  'numpy': ModuleType('numpy'), 'common': common}):
        spec.loader.exec_module(module)
    return module


adapter = load_cpu_runtime('static_adapter_under_test', 'sr_adapter.py')
Router = load_cpu_runtime('static_router_under_test', 'budget_router.py').Router


def router(arm):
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
    value.reset({'arm': arm})
    return value


class StaticRoutingTests(unittest.TestCase):
    def test_both_arms_keep_every_plan_including_first_at_declared_budget(self):
        for arm, budget in BUDGETS.items():
            c, r = adapter.make_controller(arm), router(arm)
            for i in range(7):
                r.prepare_decision(i, c.decide(i))
                self.assertEqual(r(), budget)
            self.assertEqual(r.executed, [budget] * 7)
            self.assertEqual(r.high_plans, 7 if budget == 165 else 0)
            self.assertIsNone(r.pending_decision)

    def test_controller_rejects_physics_input_and_is_resettable(self):
        c = StaticBudgetController('fixed165')
        with self.assertRaises(TypeError):
            c.decide({'physical': 'state'}, 0)
        self.assertEqual(c.decide(0)['budget'], 165)
        for invalid in (True, 1.0, 0, 2):
            with self.assertRaises(ValueError):
                c.decide(invalid)
        c.reset()
        self.assertEqual(c.decide(0)['budget'], 165)
        with self.assertRaises(ValueError):
            StaticBudgetController('acquire_once')

    def test_decision_copied_once_and_rejected_if_budget_or_arm_changes(self):
        r = router('fixed165')
        d = StaticBudgetController('fixed165').decide(0)
        for invalid in (dict(d, budget=97), dict(d, arm='fixed97'),
                        dict(d, diagnostic_state_used_for_decision=True), dict(d, plan_index=True)):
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

    def test_warmup_does_not_consume_fixed165_plan0(self):
        r = router('fixed165')
        r.prepare_decision(0, StaticBudgetController('fixed165').decide(0))
        before = copy.deepcopy((r.pending_decision, r.plan_index, r.high_plans, r.last))
        r.warm = lambda args: ('warm', args)
        r.warming = True
        self.assertEqual(r('input'), ('warm', ('input',)))
        self.assertEqual((r.pending_decision, r.plan_index, r.high_plans, r.last), before)
        self.assertEqual(r.executed, [])
        r.warming = False
        self.assertEqual(r(), 165)

    def test_original_graph_warmup_body_is_preserved(self):
        def warm_ast(path):
            tree = ast.parse(path.read_text())
            cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'Router')
            return ast.dump(next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == 'warm'))
        self.assertEqual(warm_ast(ROOT / 'budget_router.py'),
                         warm_ast(ROOT.parent / 'stage_timing_shift_20261118_v1/budget_router.py'))

    def test_fixed165_mask_is_byte_identical_to_original_global50(self):
        bank = json.loads((ROOT / 'SCHEDULES.json').read_text())
        selected = next(a for a in bank['arms'] if a['calls'] == 165)
        original = json.loads((ROOT.parent / 'global_dynamic_cache_20261025_v1/SCHEDULES.json').read_text())
        mask = original['budgets']['50']['mask']
        self.assertEqual(selected['mask'], mask)
        digest = hashlib.sha256(bytes(int(x) for row in mask for x in row)).hexdigest()
        self.assertEqual(selected['mask_sha256'], digest)
        self.assertEqual(sum(not x for row in mask for x in row), 165)


class InitialPlanTests(unittest.TestCase):
    def setUp(self):
        self.control = {'plans': [{'budget': 97, 'input_sha256': 'input',
                                  'action_sha256': 'action', 'stage_observation_sha256': 'physics'}]}

    def test_first_high_plan_requires_matching_input_and_physics_only(self):
        d = adapter.verify_control_initial_plan(self.control, 0, 165, 'input', 'physics')
        self.assertTrue(d['prefix_checked'])
        self.assertFalse(d['prefix_action_checked'])
        for inputs in (('different', 'physics'), ('input', 'different')):
            with self.assertRaises(AssertionError):
                adapter.verify_control_initial_plan(self.control, 0, 165, *inputs)

    def test_later_high_plans_are_independent_even_after_control_ended(self):
        for index in (1, 100):
            d = adapter.verify_control_initial_plan(self.control, index, 165, 'new', 'new')
            self.assertFalse(d['prefix_checked'])
            self.assertIsNone(d['prefix_matches_control97'])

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


class PairingTests(unittest.TestCase):
    def run_pair(self, task, *, alter_joint=False, missing_control=False):
        specs = [dict(arm=arm, scene_id=0, control_index=0) for arm in BUDGETS]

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

        observer_module = ModuleType('task_observer')
        observer_module.TaskObserver = Observer
        model = SimpleNamespace(_sr_router=router('fixed97'))
        restored = []
        with tempfile.TemporaryDirectory(prefix='cross_task_cpu_pair_') as tmp, ExitStack() as stack:
            tmp = Path(tmp)
            pair = tmp / 'pair.json'

            def write(path, value):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value))

            control = None if missing_control else {'episode_id': 0, 'canonical_scene_id': 0,
                                                    'pair_sha256': 'pairhash'}
            replacements = dict(ROOT=tmp, case=lambda task, index: specs[index],
                                pair_path=lambda task, index: pair, sha=lambda path: 'pairhash',
                                capture_rng=lambda: {'deterministic': True},
                                restore_rng=lambda rng: restored.append(rng), write=write,
                                np=SimpleNamespace(ascontiguousarray=lambda value: value),
                                load_control_episode=lambda task, index: control)
            for name, value in replacements.items():
                stack.enter_context(patch.object(adapter, name, value))
            stack.enter_context(patch.dict(sys.modules, {'task_observer': observer_module}))
            stack.enter_context(patch.dict(os.environ, SR_TASK=task, SR_OUTPUT=str(tmp)))
            stack.enter_context(patch('builtins.print'))
            adapter.check_scene(env, 'same instruction', 42, 0, {}, {}, None, model)
            canonical = json.loads(pair.read_text())
            self.assertEqual(canonical['initial_physics_sha256'], adapter.json_sha(canonical['initial_physics']))
            self.assertEqual(instances[0].resets, 2)
            self.assertEqual(instances[0].observations, 0, 'Admission observation must not consume plan0')
            if alter_joint:
                env.joint_angle = .1
                with self.assertRaisesRegex(AssertionError, 'Initial physical state'):
                    adapter.check_scene(env, 'same instruction', 42, 1, {}, {}, canonical, model)
                self.assertEqual(len(restored), 1)
            elif missing_control:
                with self.assertRaisesRegex(AssertionError, 'Baseline must finish'):
                    adapter.check_scene(env, 'same instruction', 42, 1, {}, {}, canonical, model)
            else:
                adapter.check_scene(env, 'same instruction', 42, 1, {}, {}, canonical, model)
                self.assertEqual(model._sr_controller.decide(0)['budget'], 165)
                self.assertEqual(len(restored), 2)
                self.assertEqual(json.loads(pair.read_text()), canonical)

    def test_all_four_tasks_share_one_canonical_scene_between_arms(self):
        for task in adapter.AUDITED_TASKS:
            self.run_pair(task)

    def test_joint_change_rejected_even_when_rgb_proprio_actor_roots_match(self):
        self.run_pair('turn_switch', alter_joint=True)

    def test_high_arm_requires_completed_control(self):
        self.run_pair('turn_switch', missing_control=True)


class StepHookTests(unittest.TestCase):
    def test_observer_only_runs_at_replans_and_cannot_change_fixed_budgets(self):
        for arm, budget in BUDGETS.items():
            observed, packages = [], []
            policy = SimpleNamespace(pending_actions=[], planning_calls=0,
                                     _sr_stage_package=None, _sr_case={'arm': arm},
                                     _sr_controller=StaticBudgetController(arm), _sr_router=router(arm))

            def observe(env):
                observed.append(env)
                return {'untrusted_diagnostic_budget': 165 if budget == 97 else 97,
                        'joint': len(observed) * .1}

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
            for i in range(5):
                self.assertEqual(policy.step('env', 'observation'), budget)
                self.assertEqual(policy.step('env', None), 'cached_action')
            self.assertEqual(len(observed), 5)
            self.assertEqual([p['decision']['budget'] for p in packages], [budget] * 5)
            self.assertTrue(all(p['selector_ms'] == p['controller_ms'] for p in packages))


if __name__ == '__main__':
    unittest.main()
