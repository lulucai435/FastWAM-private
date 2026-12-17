"""CPU contracts for a fixed position intervention and diagnostic-only observation."""
import copy
import inspect
from collections import deque
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from budget_router import Router
from position_controller import PositionController
from sr_adapter import check_scene, install_position_step


def fake_router():
    router = Router.__new__(Router)
    router.bank = {b: {'mask_sha256': str(b)} for b in (97, 165)}
    router.calls = []
    def graph(budget):
        def call(*args):
            router.calls.append(budget)
            return budget
        return call
    router.loops = {b: graph(b) for b in (97, 165)}
    router.warming = False
    router.reset({'arm': 'fixed_plan4_once'})
    return router


def decision(index, budget):
    return {'arm': 'fixed_plan4_once', 'plan_index': index, 'budget': budget}


class PositionControllerTests(unittest.TestCase):
    def test_exact_schedule_and_single_upgrade(self):
        controller = PositionController()
        results = [controller.decide(i) for i in range(113)]
        self.assertEqual([r['budget'] for r in results], [97] * 3 + [165] + [97] * 109)
        self.assertEqual([r['plan_index'] for r in results if r['triggered']], [3])
        self.assertEqual(controller.upgrade_count, 1)
        self.assertTrue(all(r['decision_input'] == 'plan_index_only' for r in results))

    def test_early_completion_does_not_trigger(self):
        for length in range(4):
            controller = PositionController()
            results = [controller.decide(i) for i in range(length)]
            self.assertEqual([r['budget'] for r in results], [97] * length)
            self.assertIsNone(controller.trigger_plan_index)
            self.assertEqual(controller.upgrade_count, 0)

    def test_reset_isolates_episodes(self):
        controller = PositionController()
        before = [controller.decide(i) for i in range(5)]
        controller.reset()
        self.assertEqual(before, [controller.decide(i) for i in range(5)])

    def test_rejects_invalid_arms_indices_and_duplicate_decisions(self):
        for arm in ('acquire_once', 'transport_once', 'fixed97', ''):
            with self.assertRaises(ValueError):
                PositionController(arm)
        controller = PositionController()
        for index in (True, False, 0.0, -1, 1, '0', None):
            with self.assertRaises(ValueError):
                controller.decide(index)
            self.assertEqual(controller.next_plan_index, 0)
        controller.decide(0)
        with self.assertRaises(ValueError):
            controller.decide(0)
        self.assertEqual(controller.next_plan_index, 1)

    def test_decision_api_has_no_observation_input(self):
        self.assertEqual(list(inspect.signature(PositionController.decide).parameters),
                         ['self', 'plan_index'])
        with self.assertRaises(TypeError):
            PositionController().decide({'phase': 'acquire'}, 0)


class RuntimeContractTests(unittest.TestCase):
    def test_one_graph_per_scored_plan_and_exact_fixed_schedule(self):
        router, controller = fake_router(), PositionController()
        expected = [97, 97, 97, 165, 97, 97]
        for index, budget in enumerate(expected):
            router.prepare_decision(index, controller.decide(index))
            self.assertEqual(router(), budget)
            self.assertEqual(router.last['shadow_extra_layer_calls'], 0)
            self.assertEqual(router.last['layer_calls'], budget)
        self.assertEqual(router.calls, expected)
        self.assertEqual(router.high_plans, 1)

    def test_router_rejects_wrong_budget_at_every_position(self):
        router = fake_router()
        for index in range(6):
            expected = 165 if index == 3 else 97
            with self.assertRaises(AssertionError):
                router.prepare_decision(index, decision(index, 97 if expected == 165 else 165))
            self.assertIsNone(router.pending_decision)
            router.prepare_decision(index, decision(index, expected))
            router()

    def test_missing_duplicate_or_wrong_index_decisions_rejected(self):
        router = fake_router()
        with self.assertRaises(AssertionError):
            router()
        with self.assertRaises(AssertionError):
            router.prepare_decision(1, decision(1, 97))
        with self.assertRaises(AssertionError):
            router.prepare_decision(0, decision(1, 97))
        with self.assertRaises(AssertionError):
            router.prepare_decision(0, decision(0, True))
        router.prepare_decision(0, decision(0, 97))
        with self.assertRaises(AssertionError):
            router.prepare_decision(0, decision(0, 97))

    def test_warmup_preserves_queued_decision_and_episode_counters(self):
        router = fake_router()
        chosen = decision(0, 97)
        chosen['extra'] = {'value': 1}
        router.prepare_decision(0, chosen)
        chosen['extra']['value'] = 999
        queued = copy.deepcopy(router.pending_decision)
        self.assertEqual(queued['decision']['extra']['value'], 1)
        router.warm = lambda args: 'warm_output'
        router.warming = True
        self.assertEqual(router(), 'warm_output')
        self.assertEqual(router.pending_decision, queued)
        self.assertEqual((router.plan_index, router.high_plans), (0, 0))
        self.assertEqual(router.calls, [])
        self.assertIsNone(router.last)
        router.warming = False
        self.assertEqual(router(), 97)

    def test_router_reset_isolates_episodes(self):
        router = fake_router()
        for index in range(4):
            router.prepare_decision(index, decision(index, 165 if index == 3 else 97))
            router()
        router.reset({'arm': 'fixed_plan4_once'})
        self.assertEqual((router.plan_index, router.high_plans), (0, 0))
        self.assertIsNone(router.last)
        self.assertIsNone(router.pending_decision)

    def test_graph_failure_does_not_commit_a_scored_plan(self):
        router = fake_router()
        router.prepare_decision(0, decision(0, 97))
        def broken_graph(*args):
            raise RuntimeError('mock inference failure')
        router.loops[97] = broken_graph
        with self.assertRaises(RuntimeError):
            router()
        self.assertEqual((router.plan_index, router.high_plans), (0, 0))
        self.assertIsNotNone(router.pending_decision)
        self.assertIsNone(router.last)

    def test_no_scene_admission_path(self):
        with patch.dict('os.environ', {'SR_TASK': 'handover_block'}), \
             patch('sr_adapter.case', return_value={'arm': 'fixed_plan4_once'}):
            with self.assertRaisesRegex(AssertionError, 'existing canonical scene'):
                check_scene(None, '', 0, 0, None, None, None, None)

    def test_observer_only_at_chunk_boundary_and_never_supplied_to_controller(self):
        for claimed_budget in (97, 165):
            observed, indices, packages = [], [], []
            class Observer:
                def observe(self, env):
                    observed.append(env.executed_actions)
                    return {'executed_actions': env.executed_actions,
                            'phase': 'acquire', 'budget': claimed_budget,
                            'success': bool(env.executed_actions % 2)}
            class Controller(PositionController):
                def decide(self, plan_index):
                    self_test.assertIs(type(plan_index), int)
                    indices.append(plan_index)
                    return super().decide(plan_index)
            class Policy:
                def __init__(self):
                    self.pending_actions = deque()
                    self.planning_calls = 0
                    self._sr_stage_package = None
                    self._sr_router = fake_router()
                    self._sr_observer = Observer()
                    self._sr_controller = Controller()
                def step(self, env, observation):
                    if not self.pending_actions:
                        packages.append(copy.deepcopy(self._sr_stage_package))
                        self._sr_router()
                        self._sr_stage_package = None
                        self.planning_calls += 1
                        self.pending_actions.extend(range(8))
                    self.pending_actions.popleft()
                    env.executed_actions += 1
            self_test = self
            policy, env = Policy(), SimpleNamespace(executed_actions=0)
            install_position_step(policy)
            for action_index in range(33):
                policy.step(env, {'current': True} if action_index % 8 == 0 else None)
            self.assertEqual(observed, [0, 8, 16, 24, 32])
            self.assertEqual(indices, [0, 1, 2, 3, 4])
            self.assertEqual(policy._sr_router.calls, [97, 97, 97, 165, 97])
            for package in packages:
                self.assertGreaterEqual(package['observer_ms'], 0)
                self.assertGreaterEqual(package['controller_ms'], 0)
                self.assertEqual(package['selector_ms'],
                                 package['observer_ms'] + package['controller_ms'])
                self.assertEqual(package['stage_observation']['budget'], claimed_budget)


if __name__ == '__main__':
    unittest.main()
