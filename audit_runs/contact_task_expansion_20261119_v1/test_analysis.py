"""CPU-only tests for paired denominators, accounting and provenance."""
import copy
import unittest

from analyze import actual_calls, build_result, paired_summary, render_report, timing_summary

ARMS = ['fixed97', 'fixed165']


def design(scenes=2):
    specs = [dict(case_id=scene * 2 + index, scene_id=scene, arm=arm, control_index=scene * 2)
             for scene in range(scenes) for index, arm in enumerate(ARMS)]
    return dict(arms=ARMS, tasks=['stamp_seal'], maximum_rollouts=len(specs),
                scenes_per_task=scenes), {'stamp_seal': specs}


def episode(spec, success=True, count=5):
    budget = 97 if spec['arm'] == 'fixed97' else 165
    plans = [dict(planning_index=i, budget=budget, layer_calls=budget,
                  shadow_extra_layer_calls=0) for i in range(count)]
    scene = spec['scene_id']
    return dict(task='stamp_seal', canonical_scene_id=scene, episode_id=spec['case_id'],
                case=spec, pair_sha256=f'pair{scene}', scene_seed=110000 + scene,
                success=success, steps=count * 8, replans=count, plans=plans,
                total_layer_calls=budget * count, total_selector_ms=1.0,
                total_selection_and_model_ms=1000.0, rollout_wall_s=2.0,
                warmup_ms=100.0, video_path='fixture.mp4')


class AnalysisTests(unittest.TestCase):
    def test_pending_arm_cannot_change_primary_denominator(self):
        config, case_map = design()
        s = case_map['stamp_seal']
        rows = [episode(s[0], False), episode(s[1], True, 4), episode(s[2], True)]
        result = build_result(config, case_map, rows)
        self.assertEqual((result['completed_rollouts'], result['complete_scenes']), (3, 1))
        self.assertEqual(result['progress_by_arm']['fixed97']['completed'], 2)
        primary = result['primary_complete_scene_comparison']
        self.assertEqual({r['completed'] for r in primary['arms'].values()}, {1})
        self.assertEqual(primary['arms']['fixed97']['success_rate'], 0)
        pair = primary['paired']['fixed165_vs_fixed97']
        self.assertEqual((pair['rescues'], pair['harms']), (1, 0))
        self.assertEqual(pair['mean_paired_rollout_actual_calls_difference'], 4 * 165 - 5 * 97)
        self.assertEqual(result['timing_diagnostics']['arms']['fixed97']['warmup_ms']['measured_rollouts'], 1)

    def test_pairing_joins_by_scene_and_checks_identity(self):
        _, case_map = design()
        s = case_map['stamp_seal']
        low = [episode(s[0], False), episode(s[2], True)]
        high = [episode(s[3], False), episode(s[1], True)]
        result = paired_summary(low, high)
        self.assertEqual((result['rescues'], result['harms']), (1, 1))
        high[1]['pair_sha256'] = 'wrong'
        with self.assertRaises(AssertionError):
            paired_summary(low, high)

    def test_fixed165_includes_first_plan_and_every_later_plan(self):
        _, case_map = design(1)
        row = episode(case_map['stamp_seal'][1])
        self.assertEqual(actual_calls(row), 5 * 165)
        row['plans'][0]['budget'] = row['plans'][0]['layer_calls'] = 97
        row['total_layer_calls'] -= 68
        with self.assertRaises(AssertionError):
            actual_calls(row)

    def test_actual_calls_require_measured_budget_and_no_shadow(self):
        _, case_map = design(1)
        row = episode(case_map['stamp_seal'][1])
        row['plans'][2]['layer_calls'] = 97
        with self.assertRaises(AssertionError):
            actual_calls(row)
        row['plans'][2]['layer_calls'] = 165
        row['plans'][2]['shadow_extra_layer_calls'] = 97
        with self.assertRaises(AssertionError):
            actual_calls(row)

    def test_design_controls_empty_result_denominators(self):
        config, case_map = design(4)
        result = build_result(config, case_map, [])
        self.assertEqual((result['expected_rollouts'], result['pending_cases']), (8, 8))
        self.assertEqual(result['expected_scenes'], 4)
        self.assertIsNone(result['primary_complete_scene_comparison']['arms']['fixed97']['success_rate'])
        self.assertIn('0/8', render_report(result))

    def test_missing_arm_duplicate_and_control_index_are_errors(self):
        config, case_map = design()
        missing = copy.deepcopy(case_map)
        missing['stamp_seal'].pop()
        with self.assertRaises(AssertionError):
            build_result(config, missing, [])
        wrong = copy.deepcopy(case_map)
        wrong['stamp_seal'][3]['control_index'] = 0
        with self.assertRaises(AssertionError):
            build_result(config, wrong, [])
        row = episode(case_map['stamp_seal'][0])
        with self.assertRaises(AssertionError):
            build_result(config, case_map, [row, row])

    def test_missing_time_is_unknown_and_not_zero(self):
        _, case_map = design(1)
        row = episode(case_map['stamp_seal'][0])
        del row['warmup_ms']
        timing = timing_summary([row])
        self.assertEqual(timing['warmup_ms']['measured_rollouts'], 0)
        self.assertIsNone(timing['warmup_ms']['total'])
        self.assertEqual(timing['rollout_wall_s']['total'], 2.0)


if __name__ == '__main__':
    unittest.main()
