"""CPU-only integration checks for timing-shift routing and prefix validation."""
import copy
import importlib.util
import json
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from position_controller import PositionController
from stage_controller import StageController
from test_stage_rules import state

ROOT = Path(__file__).resolve().parent


def load_cpu_runtime(name, filename):
    # Tests exercise routing and adapter hooks without CUDA, NumPy or PyTorch.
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


adapter = load_cpu_runtime('timing_adapter_under_test', 'sr_adapter.py')
Router = load_cpu_runtime('timing_router_under_test', 'budget_router.py').Router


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


class ScheduleTests(unittest.TestCase):
    def test_acquire_timing_moves_but_fixed_fourth_plan_does_not(self):
        for trigger in (1, 2, 3, 5):
            trajectory = [state(distance=.4 if i < trigger else .24) for i in range(7)]
            for arm in ('fixed97', 'acquire_once', 'fixed_plan4_once'):
                controller = adapter.make_controller(arm)
                route = router(arm)
                actual = []
                for index, snapshot in enumerate(trajectory):
                    decision = (controller.decide(index) if arm == 'fixed_plan4_once'
                                else controller.decide(snapshot, index))
                    route.prepare_decision(index, decision)
                    actual.append(route())
                selected = trigger if arm == 'acquire_once' else 3 if arm == 'fixed_plan4_once' else None
                expected = [165 if i == selected else 97 for i in range(7)]
                self.assertEqual(actual, expected)
                self.assertEqual(route.executed, expected, 'Every plan must execute exactly one graph')
                self.assertEqual(route.high_plans, int(selected is not None))
                self.assertIsNone(route.pending_decision)

    def test_fixed_position_counter_is_independent_and_resettable(self):
        c = PositionController()
        self.assertEqual([c.decide(i)['budget'] for i in range(8)], [97, 97, 97, 165, 97, 97, 97, 97])
        for invalid in (True, 8.0, 7, 9):
            with self.assertRaises(ValueError):
                c.decide(invalid)
        c.reset()
        self.assertEqual(c.decide(0)['budget'], 97)
        with self.assertRaises(TypeError):
            c.decide(state(), 1)

    def test_unknown_stage_retains97_and_breaks_acquire_history(self):
        c = StageController('acquire_once')
        snapshots = [state(), None, state(distance=.1), {'valid': False}, state(distance=.01)]
        decisions = [c.decide(s, i) for i, s in enumerate(snapshots)]
        self.assertEqual([d['budget'] for d in decisions], [97] * len(snapshots))
        self.assertEqual(decisions[1]['phase'], 'unknown')

    def test_no_transport_arm_enters_this_runtime(self):
        with self.assertRaises(ValueError):
            adapter.make_controller('transport_once')

    def test_frozen_stage_sources_are_byte_identical(self):
        source = ROOT.parent / 'skill_stage_budget_20261117_v1'
        for filename in ('stage_controller.py', 'stage_observer.py'):
            self.assertEqual((ROOT / filename).read_bytes(), (source / filename).read_bytes())


class RouterTests(unittest.TestCase):
    def test_queued_decision_is_copied_and_consumed_only_once(self):
        route = router('acquire_once')
        decision = StageController('acquire_once').decide(state(), 0)
        route.prepare_decision(0, decision)
        decision['budget'] = 165
        decision['eligible']['acquire_once'] = True
        self.assertEqual(route.pending_decision['decision']['budget'], 97)
        with self.assertRaises(AssertionError):
            route.prepare_decision(0, decision)
        self.assertEqual(route(), 97)
        with self.assertRaises(AssertionError):
            route()

    def test_warmup_does_not_consume_or_change_episode_state(self):
        route = router('fixed_plan4_once')
        decision = PositionController().decide(0)
        route.prepare_decision(0, decision)
        before = copy.deepcopy((route.pending_decision, route.plan_index, route.high_plans, route.last))
        route.warm = lambda args: ('warmed', args)
        route.warming = True
        self.assertEqual(route('input'), ('warmed', ('input',)))
        self.assertEqual((route.pending_decision, route.plan_index, route.high_plans, route.last), before)
        self.assertEqual(route.executed, [])
        route.warming = False
        self.assertEqual(route(), 97)

    def test_fixed_fourth_plan_schedule_rejects_forged_decisions(self):
        route = router('fixed_plan4_once')
        controller = PositionController()
        for i in range(3):
            route.prepare_decision(i, controller.decide(i))
            route()
        high = controller.decide(3)
        invalid = dict(high, budget=97, triggered=False, upgrade_count=0)
        with self.assertRaisesRegex(AssertionError, 'Fixed position'):
            route.prepare_decision(3, invalid)
        route.prepare_decision(3, high)
        route()
        with self.assertRaisesRegex(AssertionError, 'Only one upgrade'):
            route.prepare_decision(4, dict(high, plan_index=4))

    def test_router_rejects_unknown_state_upgrade_and_wrong_arm(self):
        route = router('acquire_once')
        controller = StageController('acquire_once')
        route.prepare_decision(0, controller.decide(state(), 0))
        route()
        high = controller.decide(state(distance=.2), 1)
        with self.assertRaisesRegex(AssertionError, 'Unknown stages'):
            route.prepare_decision(1, dict(high, state_known=False))
        with self.assertRaises(AssertionError):
            route.prepare_decision(1, dict(high, arm='fixed97'))
        with self.assertRaises(AssertionError):
            route.prepare_decision(True, high)
        route.prepare_decision(1, high)
        self.assertEqual(route(), 165)


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.control = {'plans': [{'budget': 97, 'input_sha256': 'input',
                                  'action_sha256': 'action', 'stage_observation_sha256': 'state'}]}

    def check(self, budget=97, *, input_hash='input', action_hash='action', stage_hash='state', diverged=False):
        return adapter.verify_control_prefix(self.control, diverged, 0, budget,
                                             input_hash, action_hash, stage_hash)

    def test_common_prefix_requires_input_action_and_physical_state(self):
        self.assertTrue(self.check()['prefix_action_checked'])
        for mismatch in ({'input_hash': 'different'}, {'action_hash': 'different'}, {'stage_hash': 'different'}):
            with self.assertRaises(AssertionError):
                self.check(**mismatch)

    def test_upgrade_requires_current_input_and_state_but_can_change_action(self):
        result = self.check(165, action_hash='upgraded_action')
        self.assertTrue(result['prefix_checked'])
        self.assertTrue(result['prefix_matches_control97'])
        self.assertFalse(result['prefix_action_checked'])
        for mismatch in ({'input_hash': 'different'}, {'stage_hash': 'different'}):
            with self.assertRaises(AssertionError):
                self.check(165, **mismatch)

    def test_comparison_stops_only_after_executed_upgrade(self):
        result = self.check(diverged=True, input_hash='new_input', action_hash='new_action', stage_hash='new_state')
        self.assertFalse(result['prefix_checked'])
        self.assertIsNone(result['prefix_matches_control97'])
        with self.assertRaisesRegex(AssertionError, 'Baseline ended'):
            adapter.verify_control_prefix(self.control, False, 1, 165, 'input', 'action', 'state')

    def test_snapshot_is_frozen_and_hash_is_canonical(self):
        snapshot = state()
        frozen = adapter.json_snapshot(snapshot)
        digest = adapter.json_sha(frozen)
        snapshot['object']['pose']['p'][0] = 2.
        self.assertEqual(adapter.json_sha(frozen), digest)
        self.assertNotEqual(adapter.json_sha(snapshot), digest)
        self.assertEqual(adapter.json_sha({'a': 1, 'b': 2}), adapter.json_sha({'b': 2, 'a': 1}))
        with self.assertRaises(ValueError):
            adapter.json_snapshot({'bad': float('nan')})


class PairingHookTests(unittest.TestCase):
    def run_pair_case(self, *, altered=False):
        perturbation = {'version': 'native_xy_bands_v1', 'band': 'near',
                        'xlim': [.1, .2], 'ylim': [.1, .2], 'object_attribute': 'mug'}
        initial = {'before': [0., 0., .8], 'after': [.15, .15, .8]}
        specs = [{'arm': arm, 'scene_id': 0, 'perturbation': perturbation}
                 for arm in ('fixed97', 'acquire_once', 'fixed_plan4_once')]

        class Array:
            def tobytes(self):
                return b'exact_scene'

        observation = {'observation': {name: {'rgb': Array()}
                                      for name in ('head_camera', 'left_camera', 'right_camera')},
                       'joint_action': {'vector': Array()}}
        env = SimpleNamespace(get_obs=lambda: observation,
                              scene=SimpleNamespace(get_all_actors=lambda: []),
                              _sr_initial_perturbation=copy.deepcopy(initial))
        model = SimpleNamespace(_sr_router=router('fixed97'))
        restored = []
        with tempfile.TemporaryDirectory(dir=ROOT, prefix='cpu_pair_test_') as tmp, ExitStack() as stack:
            tmp = Path(tmp)
            pair = tmp / 'pair.json'

            def write(path, value):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value))

            replacements = dict(ROOT=tmp, case=lambda task, index: specs[index],
                                pair_path=lambda task, index: pair, sha=lambda path: 'pairhash',
                                capture_rng=lambda: {'deterministic': True},
                                restore_rng=lambda rng: restored.append(rng), write=write,
                                np=SimpleNamespace(ascontiguousarray=lambda value: value),
                                load_control_episode=lambda task, index: {
                                    'episode_id': 0, 'canonical_scene_id': 0, 'pair_sha256': 'pairhash'})
            for name, value in replacements.items():
                stack.enter_context(patch.object(adapter, name, value))
            stack.enter_context(patch.dict(os.environ, SR_TASK='hanging_mug', SR_OUTPUT=str(tmp)))
            stack.enter_context(patch('builtins.print'))
            adapter.check_scene(env, 'instruction', 42, 0, {}, {}, None, model)
            canonical = json.loads(pair.read_text())
            self.assertEqual(canonical['perturbation'], perturbation)
            self.assertEqual(canonical['initial_perturbation'], initial)
            self.assertIsInstance(model._sr_controller, StageController)
            if altered:
                env._sr_initial_perturbation['after'][0] += .01
                with self.assertRaisesRegex(AssertionError, 'Native initial-position'):
                    adapter.check_scene(env, 'instruction', 42, 1, {}, {}, canonical, model)
                self.assertEqual(len(restored), 1)
            else:
                adapter.check_scene(env, 'instruction', 42, 1, {}, {}, canonical, model)
                self.assertIsInstance(model._sr_controller, StageController)
                adapter.check_scene(env, 'instruction', 42, 2, {}, {}, canonical, model)
                self.assertIsInstance(model._sr_controller, PositionController)
                self.assertEqual(len(restored), 3)
                self.assertEqual(json.loads(pair.read_text()), canonical)

    def test_all_three_arms_use_one_canonical_native_scene(self):
        self.run_pair_case()

    def test_replay_rejects_changed_initial_perturbation(self):
        self.run_pair_case(altered=True)


class StepHookTests(unittest.TestCase):
    def test_fixed_plan_hook_observes_only_replans_and_never_passes_state_to_counter(self):
        observed, packages = [], []
        policy = SimpleNamespace(pending_actions=[], planning_calls=0,
                                 _sr_stage_package=None, _sr_case={'arm': 'fixed_plan4_once'},
                                 _sr_controller=PositionController(),
                                 _sr_router=router('fixed_plan4_once'))

        def observe(env):
            observed.append(env)
            return state(distance=.05 * len(observed))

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
            self.assertEqual(policy.step('env', 'observation'), 165 if i == 3 else 97)
            self.assertEqual(policy.step('env', None), 'cached_action')
        self.assertEqual(len(observed), 5)
        self.assertEqual(len(packages), 5)
        self.assertEqual(policy._sr_controller.upgrade_count, 1)
        for package in packages:
            self.assertEqual(package['decision']['decision_input'], 'plan_index_only')
            self.assertEqual(package['stage_observation_sha256'], adapter.json_sha(package['stage_observation']))
            self.assertGreaterEqual(package['observer_ms'], 0.)
            self.assertGreaterEqual(package['controller_ms'], 0.)
            self.assertEqual(package['selector_ms'], package['observer_ms'] + package['controller_ms'])


if __name__ == '__main__':
    unittest.main()
