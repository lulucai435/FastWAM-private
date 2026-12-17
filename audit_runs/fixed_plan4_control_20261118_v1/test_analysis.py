"""CPU tests for paired evidence and trajectory replay interpretation."""
import copy
import unittest

from analyze import compare_to_acquire, summarize


def episode(trigger=3, success=True, scene=0):
    plans = [dict(budget=165 if i == trigger else 97, input_sha256=f'in{i}',
                  action_sha256=f'act{i}', stage_observation_sha256=f'stage{i}')
             for i in range(5)]
    return dict(task='handover_block', canonical_scene_id=scene,
                pair_sha256=f'pair{scene}', scene_seed=100 + scene, plans=plans,
                success=success, triggered=trigger is not None, trigger_plan=trigger,
                steps=40, replans=5, total_layer_calls=sum(p['budget'] for p in plans),
                total_selection_and_model_ms=1000.0, total_selector_ms=1.0)


class ComparisonTests(unittest.TestCase):
    def test_same_success_is_insufficient_for_exact_replay(self):
        acquire = episode()
        fixed = copy.deepcopy(acquire)
        self.assertTrue(compare_to_acquire(acquire, fixed)['expected_equal_replay_confirmed'])
        fixed['plans'][4]['action_sha256'] = 'different'
        result = compare_to_acquire(acquire, fixed)
        self.assertTrue(result['same_success'])
        self.assertTrue(result['realized_budget_sequence_equal'])
        self.assertFalse(result['expected_equal_replay_confirmed'])

    def test_different_position_does_not_count_as_replay_evidence(self):
        result = compare_to_acquire(episode(trigger=2), episode(trigger=3))
        self.assertFalse(result['expected_same_budget_policy'])
        self.assertFalse(result['realized_budget_sequence_equal'])
        self.assertIsNone(result['expected_equal_replay_confirmed'])

    def test_rescue_and_harm_require_matching_canonical_scene(self):
        controls = [episode(None, False, 0), episode(None, True, 1)]
        results = [episode(3, True, 0), episode(3, False, 1)]
        summary = summarize(results, controls)
        self.assertEqual(summary['paired_rescues'], 1)
        self.assertEqual(summary['paired_harms'], 1)
        with self.assertRaises(AssertionError):
            summarize(results, list(reversed(controls)))

    def test_unfinished_case_cannot_supply_replay_evidence(self):
        result = compare_to_acquire(episode(), None)
        self.assertFalse(result['fixed4_completed'])
        self.assertNotIn('expected_equal_replay_confirmed', result)
        self.assertIsNone(summarize([])['success_rate'])


if __name__ == '__main__':
    unittest.main()
