"""CPU checks for routing cost, warmup isolation, and the plan boundary hook."""
import copy
from collections import deque
from types import SimpleNamespace
import unittest

from budget_router import Router
from sr_adapter import install_stage_step


def fake_router(arm='acquire_once'):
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
    router.reset({'arm': arm})
    return router


class RuntimeContractTests(unittest.TestCase):
    def test_one_graph_per_scored_plan_and_single_upgrade(self):
        router = fake_router()
        for index, budget in enumerate((97, 165, 97)):
            router.prepare_decision(index, {'budget': budget})
            self.assertEqual(router(), budget)
        self.assertEqual(router.calls, [97, 165, 97])
        self.assertEqual(router.high_plans, 1)
        self.assertEqual(router.last['shadow_extra_layer_calls'], 0)
        with self.assertRaises(AssertionError):
            router.prepare_decision(3, {'budget': 165})

    def test_missing_duplicate_or_wrong_index_decisions_rejected(self):
        router = fake_router()
        with self.assertRaises(AssertionError):
            router()
        with self.assertRaises(AssertionError):
            router.prepare_decision(1, {'budget': 97})
        router.prepare_decision(0, {'budget': 97})
        with self.assertRaises(AssertionError):
            router.prepare_decision(0, {'budget': 97})

    def test_first_plan_and_control_budget_constraints(self):
        router = fake_router()
        with self.assertRaises(AssertionError):
            router.prepare_decision(0, {'budget': 165})
        with self.assertRaises(AssertionError):
            router.prepare_decision(0, {'budget': True})
        router = fake_router('fixed97')
        router.prepare_decision(0, {'budget': 97})
        router()
        with self.assertRaises(AssertionError):
            router.prepare_decision(1, {'budget': 165})

    def test_warmup_preserves_queued_scored_decision(self):
        router = fake_router()
        decision = {'budget': 97, 'metrics': {'distance': .2}}
        router.prepare_decision(0, decision)
        decision['metrics']['distance'] = 999
        queued = copy.deepcopy(router.pending_decision)
        router.warm = lambda args: 'warm_output'
        router.warming = True
        self.assertEqual(router(), 'warm_output')
        self.assertEqual(router.pending_decision, queued)
        self.assertEqual(router.plan_index, 0)
        self.assertEqual(router.high_plans, 0)
        self.assertEqual(router.calls, [])
        router.warming = False
        self.assertEqual(router(), 97)

    def test_reset_isolates_episodes(self):
        router = fake_router()
        for index, budget in enumerate((97, 165)):
            router.prepare_decision(index, {'budget': budget})
            router()
        router.reset({'arm': 'transport_once'})
        self.assertEqual((router.plan_index, router.high_plans), (0, 0))
        self.assertIsNone(router.last)
        self.assertIsNone(router.pending_decision)

    def test_graph_failure_does_not_commit_a_scored_plan(self):
        router = fake_router()
        router.prepare_decision(0, {'budget': 97})
        def broken_graph(*args):
            raise RuntimeError('mock inference failure')
        router.loops[97] = broken_graph
        with self.assertRaises(RuntimeError):
            router()
        self.assertEqual(router.plan_index, 0)
        self.assertIsNotNone(router.pending_decision)

    def test_observation_and_decision_only_at_chunk_boundary(self):
        observed, decisions = [], []
        class Observer:
            def observe(self, env):
                observed.append(env.executed_actions)
                return {'executed_actions': env.executed_actions}
        class Controller:
            def decide(self, snapshot, plan_index):
                decisions.append((plan_index, snapshot['executed_actions']))
                return {'budget': 97 if plan_index == 0 else 165}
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
                    self._sr_router()
                    self._sr_stage_package = None
                    self.planning_calls += 1
                    self.pending_actions.extend(range(8))
                self.pending_actions.popleft()
                env.executed_actions += 1
        policy, env = Policy(), SimpleNamespace(executed_actions=0)
        install_stage_step(policy)
        for action_index in range(9):
            policy.step(env, {'current': True} if action_index in (0, 8) else None)
        self.assertEqual(observed, [0, 8])
        self.assertEqual(decisions, [(0, 0), (1, 8)])
        self.assertEqual(policy._sr_router.calls, [97, 165])
        self.assertEqual(env.executed_actions, 9)


if __name__ == '__main__':
    unittest.main()
