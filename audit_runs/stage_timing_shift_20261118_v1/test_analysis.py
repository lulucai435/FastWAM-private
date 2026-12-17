"""CPU-only tests of paired denominators, trigger distinction and measured costs."""
import copy
import unittest

from analyze import actual_calls, build_result, compare_schedules, paired_summary, render_report, summarize
from position_controller import PositionController

ARMS = ['fixed97', 'acquire_once', 'fixed_plan4_once']


def design(scenes=2):
    specs = []
    for scene in range(scenes):
        for arm_index, arm in enumerate(ARMS):
            specs.append(dict(case_id=scene * len(ARMS) + arm_index, scene_id=scene,
                              arm=arm, control_index=scene * len(ARMS),
                              perturbation={'band': 'near' if scene % 2 == 0 else 'far'}))
    return dict(arms=ARMS, tasks=['handover_block'], maximum_rollouts=len(specs),
                scenes_per_task=scenes, fixed_plan_index0=3), {'handover_block': specs}


def episode(spec, success=True, trigger=None, plans=5):
    rows = []
    controller = PositionController() if spec['arm'] == 'fixed_plan4_once' else None
    for i in range(plans):
        budget = 165 if i == trigger else 97
        decision = controller.decide(i) if controller else {
            'phase': 'acquire_proxy', 'rule': 'first_eligible_acquire_once'}
        if controller is not None:
            assert decision['budget'] == budget
        rows.append(dict(planning_index=i, budget=budget, layer_calls=budget,
                         shadow_extra_layer_calls=0, input_sha256=f'in{i}',
                         action_sha256=f'action{i}', stage_observation_sha256=f'stage{i}',
                         decision=decision))
    scene = spec['scene_id']
    return dict(task='handover_block', canonical_scene_id=scene, episode_id=spec['case_id'],
                case=spec, pair_sha256=f'pair{scene}', scene_seed=12300 + scene,
                success=success, steps=plans * 8, replans=plans, plans=rows,
                triggered=trigger is not None, trigger_plan=trigger,
                total_layer_calls=sum(p['layer_calls'] for p in rows),
                total_selector_ms=1.0, total_selection_and_model_ms=1000.0,
                rollout_wall_s=2.0, warmup_ms=100.0, video_path='fixture.mp4')


class AnalysisTests(unittest.TestCase):
    def test_real_position_decision_does_not_have_stage_phase(self):
        _, case_map = design(scenes=1)
        row = episode(case_map['handover_block'][2], trigger=3)
        self.assertNotIn('phase', row['plans'][3]['decision'])
        self.assertEqual(summarize([row])['trigger_phases'], {'fixed_position': 1})

    def test_pending_triplets_do_not_change_primary_denominator(self):
        config, case_map = design()
        s = case_map['handover_block']
        rows = [episode(s[0], False), episode(s[1], True, 2), episode(s[2], False, 3),
                episode(s[3], True), episode(s[4], False, 3)]
        result = build_result(config, case_map, rows)
        self.assertEqual((result['expected_scenes'], result['complete_scenes']), (2, 1))
        self.assertEqual(result['completed_rollouts'], 5)
        self.assertEqual(result['arms']['fixed97']['completed'], 2)
        primary = result['primary_complete_scene_comparison']
        self.assertEqual({s['completed'] for s in primary['arms'].values()}, {1})
        self.assertEqual(primary['paired']['acquire_once_vs_fixed97']['rescues'], 1)
        self.assertEqual(primary['paired']['acquire_once_vs_fixed97']['harms'], 0)
        available = result['available_pairwise_comparisons']['acquire_once_vs_fixed97']
        self.assertEqual((available['paired_scenes'], available['rescues'], available['harms']), (2, 1, 1))
        self.assertEqual(result['different_from_plan4_subset']['scene_count'], 1)
        self.assertEqual(result['declared_subgroups']['handover_block/far']['complete_scenes'], 0)

    def test_pairing_joins_by_scene_and_checks_provenance(self):
        _, case_map = design()
        s = case_map['handover_block']
        controls = [episode(s[0], False), episode(s[3], True)]
        acquired = [episode(s[4], False, 3), episode(s[1], True, 2)]
        result = paired_summary(controls, acquired)
        self.assertEqual((result['rescues'], result['harms']), (1, 1))
        acquired[1]['pair_sha256'] = 'other-pair'
        with self.assertRaises(AssertionError):
            paired_summary(controls, acquired)

    def test_actual_calls_reject_requested_budget_only_evidence(self):
        _, case_map = design()
        row = episode(case_map['handover_block'][1], trigger=2)
        self.assertEqual(actual_calls(row), 97 * 4 + 165)
        row['plans'][2]['layer_calls'] = 97
        with self.assertRaises(AssertionError):
            actual_calls(row)

    def test_no_trigger_early_termination_has_no_imputed_difference(self):
        _, case_map = design()
        spec = case_map['handover_block'][1]
        early = compare_schedules(episode(spec, trigger=None, plans=2), None, 3)
        self.assertTrue(early['untriggered_before_fixed_position'])
        self.assertFalse(early['differs_from_fixed_schedule_on_acquire_path'])
        late = compare_schedules(episode(spec, trigger=None, plans=5), None, 3)
        self.assertTrue(late['differs_from_fixed_schedule_on_acquire_path'])
        self.assertFalse(late['different_trigger_position'])
        self.assertNotIn('same_observed_schedule_replay_confirmed', late)

    def test_equal_success_and_budget_do_not_prove_exact_replay(self):
        _, case_map = design()
        s = case_map['handover_block']
        acquire, fixed = episode(s[1], trigger=3), episode(s[2], trigger=3)
        self.assertTrue(compare_schedules(acquire, fixed, 3)['same_observed_schedule_replay_confirmed'])
        fixed['plans'][4]['action_sha256'] = 'different'
        result = compare_schedules(acquire, fixed, 3)
        self.assertTrue(result['realized_budget_sequence_equal'])
        self.assertTrue(result['endpoint_exact'])
        self.assertFalse(result['same_observed_schedule_replay_confirmed'])

    def test_design_controls_counts_with_no_results(self):
        config, case_map = design(scenes=4)
        result = build_result(config, case_map, [])
        self.assertEqual((result['expected_rollouts'], result['pending_cases']), (12, 12))
        self.assertEqual(result['expected_scenes'], 4)
        self.assertIsNone(result['primary_complete_scene_comparison']['arms']['fixed97']['success_rate'])
        self.assertEqual(len(result['scenes']), 4)
        self.assertIn('0/12', render_report(result))

    def test_missed_trigger_is_separate_from_equal_upgrade_timing(self):
        config, case_map = design()
        s = case_map['handover_block']
        rows = [episode(s[0]), episode(s[1], trigger=2), episode(s[2], trigger=3),
                episode(s[3]), episode(s[4], trigger=None), episode(s[5], trigger=3)]
        result = build_result(config, case_map, rows)
        self.assertEqual(result['different_from_plan4_subset']['scene_count'], 2)
        self.assertEqual(result['equal_one_upgrade_different_timing_subset']['scene_count'], 1)
        self.assertEqual(result['missed_acquire_subset']['scene_count'], 1)
        missed = result['missed_acquire_subset']['arms']
        self.assertEqual(missed['acquire_once']['total_incremental_calls_over97_at_same_rollout_length'], 0)
        self.assertEqual(missed['fixed_plan4_once']['total_incremental_calls_over97_at_same_rollout_length'], 68)

    def test_same_policy_replay_failure_is_an_integrity_issue(self):
        config, case_map = design(scenes=1)
        s = case_map['handover_block']
        rows = [episode(s[0]), episode(s[1], trigger=3), episode(s[2], trigger=3)]
        rows[2]['plans'][4]['action_sha256'] = 'changed'
        result = build_result(config, case_map, rows)
        self.assertEqual(result['status'], 'audit_failed')
        self.assertEqual(result['completion_status'], 'complete')
        self.assertEqual(len(result['integrity_issues']), 1)
        self.assertIn('一致性核验失败', render_report(result))

    def test_missing_arm_and_duplicate_episode_are_not_silent(self):
        config, case_map = design()
        missing = copy.deepcopy(case_map)
        missing['handover_block'].pop()
        with self.assertRaises(AssertionError):
            build_result(config, missing, [])
        row = episode(case_map['handover_block'][0])
        with self.assertRaises(AssertionError):
            build_result(config, case_map, [row, row])


if __name__ == '__main__':
    unittest.main()
