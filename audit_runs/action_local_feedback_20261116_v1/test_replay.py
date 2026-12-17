"""CPU checks for the recorded-action execution path, without a simulator."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import replay_support as support


class FakeEnv:
    def __init__(self, stop_after=None, fail_at=None):
        self.eval_success = False
        self.take_action_cnt = 0
        self.step_lim = 100
        self.observations = 0
        self.actions = []
        self.stop_after = stop_after
        self.fail_at = fail_at

    def get_obs(self):
        self.observations += 1
        return {'number': self.observations}

    def take_action(self, action, action_type):
        assert action_type == 'qpos'
        self.actions.append(action.copy())
        self.take_action_cnt += 1
        if self.take_action_cnt == self.fail_at:
            raise RuntimeError('Synthetic native failure')
        if self.take_action_cnt == self.stop_after:
            self.eval_success = True


class FakeRecorder:
    def __init__(self):
        self.events = []

    def begin_action(self, plan_index, action_index, phase):
        self.events.append(('begin', plan_index, action_index, phase))

    def end_action(self, error=None):
        self.events.append(('end', None if error is None else str(error)))


class ReplayTests(unittest.TestCase):
    def test_action_shape_and_finiteness(self):
        self.assertEqual(support.action_array(np.zeros((32, 14))).dtype, np.float32)
        for invalid in (np.zeros((8, 14)), np.full((32, 14), np.nan)):
            with self.assertRaises(ValueError):
                support.action_array(invalid)

    def test_native_observation_cadence_and_order(self):
        env, recorder = FakeEnv(), FakeRecorder()
        actions = np.arange(112, dtype=np.float32).reshape(8, 14)
        observation = env.get_obs()
        result = support.execute_chunk(env, recorder, actions, 10, 'candidate', observation)
        self.assertEqual(env.observations, 8)
        self.assertEqual(result['executed_actions'], 8)
        np.testing.assert_array_equal(env.actions, actions)
        self.assertEqual(len(recorder.events), 16)
        self.assertEqual(recorder.events[0], ('begin', 10, 0, 'candidate'))

    def test_no_preexisting_observation_still_gets_eight(self):
        env = FakeEnv()
        support.execute_chunk(env, FakeRecorder(), np.zeros((8, 14)), 0, 'prefix')
        self.assertEqual(env.observations, 8)

    def test_native_early_success_does_not_advance_remaining_actions(self):
        env, recorder = FakeEnv(stop_after=3), FakeRecorder()
        result = support.execute_chunk(env, recorder, np.zeros((8, 14)), 2, 'candidate')
        self.assertEqual(result['requested_actions'], 8)
        self.assertEqual(result['executed_actions'], 3)
        self.assertTrue(result['native_success'])
        self.assertEqual(env.observations, 3)
        self.assertEqual(len(recorder.events), 6)

    def test_native_limit_does_not_advance_remaining_actions(self):
        env = FakeEnv()
        env.step_lim = 2
        result = support.execute_chunk(env, FakeRecorder(), np.zeros((8, 14)), 2, 'candidate')
        self.assertEqual(result['executed_actions'], 2)
        self.assertTrue(result['native_step_limit_reached'])

    def test_native_error_finishes_current_action_with_error(self):
        env, recorder = FakeEnv(fail_at=1), FakeRecorder()
        with self.assertRaises(RuntimeError):
            support.execute_chunk(env, recorder, np.zeros((8, 14)), 2, 'candidate')
        self.assertEqual(recorder.events[-1], ('end', 'Synthetic native failure'))

    def test_terminal_state_is_not_executed(self):
        env = FakeEnv()
        env.eval_success = True
        result = support.execute_chunk(env, FakeRecorder(), np.zeros((8, 14)), 1, 'candidate')
        self.assertEqual(result['executed_actions'], 0)
        self.assertEqual(env.observations, 0)

    def test_array_hash_is_dtype_sensitive(self):
        value = np.zeros((32, 14))
        self.assertNotEqual(support.array_sha(value.astype(np.float32)), support.array_sha(value.astype(np.float64)))

    def test_json_write_rejects_nonfinite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'result.json'
            with self.assertRaises(ValueError):
                support.write(path, {'value': float('nan')})
            self.assertFalse(path.exists())


if __name__ == '__main__':
    unittest.main()
