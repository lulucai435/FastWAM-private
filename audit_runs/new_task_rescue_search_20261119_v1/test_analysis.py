"""CPU checks for repeated-scene accounting and canonical-only evaluation."""
import ast
import copy
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from analyze import actual_calls, build_result, render_report, timing_summary


def design(tasks=('turn_switch', 'press_stapler'), windows=((0, 1), (1, 2), (3, 4))):
    cases = {}
    for scene, task in enumerate(tasks):
        cases[task] = [dict(task=task, case_id=i, scene_id=scene, scene_seed=100 + scene,
                           kind='window', arm='window165', name=f'p{start + 1}_w{width}',
                           start=start, width=width, control_index=2 * scene,
                           source_control_case_id=2 * scene, pair_path=f'pair{scene}.json',
                           pair_sha256=f'pair{scene}',
                           source_control=dict(path=f'{task}_97.json', sha256='source97'),
                           source_high=dict(path=f'{task}_165.json', sha256='source165'))
                       for i, (start, width) in enumerate(windows)]
    return dict(tasks=list(tasks), maximum_rollouts=sum(map(len, cases.values())),
                task_seed_starts={task: 100 + scene for scene, task in enumerate(tasks)}), cases


def episode(spec, success=False, count=8, arm=None):
    spec = copy.deepcopy(spec)
    if arm is not None:
        spec['arm'] = arm
        spec['case_id'] = spec['source_control_case_id'] + int(arm == 'fixed165')
    if spec['arm'] in ('fixed97', 'fixed165'):
        budgets = [97 if spec['arm'] == 'fixed97' else 165] * count
    else:
        budgets = [165 if spec['start'] <= i < spec['start'] + spec['width'] else 97 for i in range(count)]
    return dict(task=spec['task'], canonical_scene_id=spec['scene_id'], episode_id=spec['case_id'],
        case=spec, scene_seed=spec['scene_seed'], pair_sha256=spec['pair_sha256'], success=success,
        steps=count * 8, replans=count, total_layer_calls=sum(budgets), high_plans=budgets.count(165),
        plans=[dict(planning_index=i, budget=b, layer_calls=b, shadow_extra_layer_calls=0, wall_ms=2.0)
               for i, b in enumerate(budgets)], total_planning_ms=2.0 * count, rollout_wall_s=3.,
        video_path='fixture.mp4')


def baselines(cases):
    return [episode(specs[0], arm=arm) for specs in cases.values() for arm in ('fixed97', 'fixed165')]


class AnalysisTests(unittest.TestCase):
    def test_pending_is_unknown_and_scene_denominator_is_not_window_count(self):
        config, cases = design()
        result = build_result(config, cases, [], baselines(cases))
        self.assertEqual((result['expected_rollouts'], result['pending_cases']), (6, 6))
        self.assertEqual((result['selected_development_scenes'], result['source_baseline_records']), (2, 4))
        self.assertEqual(result['status'], 'running_or_prepared')
        for scene in result['scenes']:
            for row in scene['windows']:
                self.assertEqual(row['status'], 'pending')
                self.assertIsNone(row['success'])
                self.assertIsNone(row['reached_window'])
                self.assertIsNone(row['actual'])
        self.assertIn('0/6', render_report(result))
        self.assertNotIn('success_rate', str(result))

    def test_success_does_not_complete_remaining_windows(self):
        config, cases = design()
        rows = [episode(cases['turn_switch'][0], success=True, count=3)]
        result = build_result(config, cases, rows, baselines(cases))
        self.assertEqual(result['pending_cases'], 5)
        self.assertEqual(result['scenes_with_observed_rescue'], 1)
        self.assertEqual(result['complete_scene_searches'], 0)
        self.assertEqual(result['scenes'][0]['minimum_tested_successful_upgrade_count'], 1)
        self.assertEqual(result['scenes'][0]['successful_executed_upgrade_coverage_plan1'], [1])
        self.assertEqual(result['scenes'][0]['windows'][0]['actual_total_calls_difference_vs_source97'],
                         3 * 97 + 68 - 8 * 97)

    def test_all_declared_windows_required_for_complete(self):
        config, cases = design(windows=((0, 1), (1, 2)))
        rows = [episode(spec, success=spec['case_id'] == 0) for specs in cases.values() for spec in specs]
        result = build_result(config, cases, rows, baselines(cases))
        self.assertEqual((result['status'], result['pending_cases']), ('complete', 0))
        self.assertEqual(result['complete_scene_searches'], 2)
        self.assertEqual(result['new_window_compute']['total_actual_high_plans'], 6)

    def test_truncated_window_and_coverage_use_actual_upgrade_count(self):
        config, cases = design(tasks=('turn_switch',), windows=((2, 4),))
        row = episode(cases['turn_switch'][0], success=True, count=3)
        result = build_result(config, cases, [row], baselines(cases))
        scene = result['scenes'][0]
        self.assertEqual(scene['minimum_tested_successful_upgrade_count'], 1)
        self.assertEqual(scene['minimum_tested_successful_planned_width'], 4)
        self.assertEqual(scene['successful_planned_window_coverage_plan1'], [3, 4, 5, 6])
        self.assertEqual(scene['successful_executed_upgrade_coverage_plan1'], [3])
        tested = scene['windows'][0]
        self.assertTrue(tested['reached_window'])
        self.assertFalse(tested['completed_planned_window'])
        self.assertEqual(tested['actual']['maximum_consecutive165_plans'], 1)
        self.assertEqual(tested['actual']['high_budget_model_ms'], 2.)
        self.assertEqual(tested['actual']['actual_extra_calls_above97_on_same_plan_count'], 68)

    def test_unreached_window_has_no_executed_upgrade(self):
        config, cases = design(tasks=('turn_switch',), windows=((12, 1),))
        result = build_result(config, cases, [episode(cases['turn_switch'][0])], baselines(cases))
        row = result['scenes'][0]['windows'][0]
        self.assertFalse(row['reached_window'])
        self.assertEqual(row['actual']['actual_high_plans'], 0)
        self.assertEqual(row['actual']['maximum_budget_reached'], 97)
        self.assertIsNone(result['scenes'][0]['minimum_tested_successful_upgrade_count'])

    def test_accounting_rejects_wrong_schedule_shadow_and_counts(self):
        _, cases = design()
        row = episode(cases['turn_switch'][1])
        actual_calls(row)
        for mutation in ('budget', 'shadow', 'total'):
            wrong = copy.deepcopy(row)
            if mutation == 'budget':
                wrong['plans'][0]['budget'] = wrong['plans'][0]['layer_calls'] = 165
                wrong['total_layer_calls'] += 68
            elif mutation == 'shadow':
                wrong['plans'][1]['shadow_extra_layer_calls'] = 97
            else:
                wrong['total_layer_calls'] += 1
            with self.assertRaises(AssertionError):
                actual_calls(wrong)

    def test_duplicate_windows_and_results_are_errors(self):
        config, cases = design()
        row = episode(cases['turn_switch'][0])
        with self.assertRaises(AssertionError):
            build_result(config, cases, [row, row], baselines(cases))
        wrong = copy.deepcopy(cases)
        wrong['turn_switch'][1]['start'] = wrong['turn_switch'][0]['start']
        wrong['turn_switch'][1]['width'] = wrong['turn_switch'][0]['width']
        with self.assertRaises(AssertionError):
            build_result(config, wrong, [], baselines(cases))

    def test_source_seed_pair_and_both_failure_are_required(self):
        config, cases = design()
        for field, value in [('scene_seed', -1), ('pair_sha256', 'wrong'), ('success', True)]:
            sources = baselines(cases)
            sources[0][field] = value
            with self.assertRaises(AssertionError):
                build_result(config, cases, [], sources)
        with self.assertRaises(AssertionError):
            build_result(config, cases, [], baselines(cases)[:-1])

    def test_canonical_scene_id_does_not_follow_new_case_number(self):
        config, cases = design()
        rows = [episode(cases['press_stapler'][0]), episode(cases['press_stapler'][2])]
        result = build_result(config, cases, rows, baselines(cases))
        scene = next(s for s in result['scenes'] if s['task'] == 'press_stapler')
        self.assertEqual(scene['scene_id'], 1)
        self.assertEqual([w['case_id'] for w in scene['windows']], [0, 1, 2])
        rows[0]['canonical_scene_id'] = 0
        with self.assertRaises(AssertionError):
            build_result(config, cases, rows, baselines(cases))

    def test_missing_time_is_unknown(self):
        _, cases = design()
        row = episode(cases['turn_switch'][0])
        timing = timing_summary([row])
        self.assertEqual(timing['warmup_ms']['measured_rollouts'], 0)
        self.assertIsNone(timing['warmup_ms']['total'])
        self.assertEqual(timing['rollout_wall_s']['total'], 3.)

    def test_eval_rebuilds_source_scene_and_runs_every_case_after_success(self):
        import common
        config, cases = design()
        specs = cases['press_stapler']
        task, scene = 'press_stapler', 1
        pair = dict(task=task, episode_id=scene, scene_seed=101, instruction='frozen instruction',
                    setup_rng='setup', episode_info={'frozen': True}, rollout_rng='rollout')
        tree = ast.parse((Path(__file__).parent / 'robotwin_root/script/eval_policy.py').read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'eval_policy')
        rendered = ast.unparse(node)
        self.assertNotIn('play_once', rendered)
        self.assertNotIn('scene_admission', rendered)
        records, setups, rngs = [], [], []
        model = SimpleNamespace()
        class Env:
            eval_video_path = None
            render_freq = 0
            step_lim = 8
            def setup_demo(self, now_ep_num, seed, **kwargs):
                setups.append((now_ep_num, seed)); self.take_action_cnt = 0; self.eval_success = False
            def set_instruction(self, instruction):
                self.instruction = instruction
            def close_env(self, **kwargs):
                pass
            def get_obs(self):
                return {}
        env = Env()
        def policy_eval(env, model, observation):
            env.take_action_cnt += 8; env.eval_success = True
        def check_scene(env, instruction, seed, index, info, setup_rng, existing, model):
            self.assertEqual((instruction, info, existing), (pair['instruction'], pair['episode_info'], pair))
            rngs.append(existing['rollout_rng']); model.index = index
        adapter = SimpleNamespace(load_pair=lambda index: pair, restore_rng=rngs.append,
            check_scene=check_scene, record_episode=lambda env, succ, seed, model: records.append(model.index))
        namespace = dict(os=os, Path=Path,
                         eval_function_decorator=lambda policy, name: policy_eval if name == 'eval' else lambda model: None)
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<cpu_eval_harness>', 'exec'), namespace)
        with patch.dict('sys.modules', sr_adapter=adapter), patch.dict(os.environ, SR_METHOD='search'), \
             patch.object(common, 'cases', lambda task: specs), patch.object(common, 'case', lambda task, i: specs[i]), \
             patch.object(common, 'protocol', lambda: config), patch.object(common, 'pair_path', lambda task, i: 'pair'), \
             patch.object(common, 'sha', lambda path: 'pair1'), patch.object(common, 'load_episode', lambda *args: None):
            namespace['eval_policy'](task, env, dict(policy_name='fake', clear_cache_freq=1), model,
                                     st_seed=101, test_num=len(specs))
        self.assertEqual(records, [0, 1, 2])
        self.assertEqual(setups, [(1, 101)] * 3)
        self.assertEqual(rngs, ['setup', 'rollout'] * 3)
        self.assertEqual(env.test_num, 3)
        self.assertEqual(env.suc, 3)


if __name__ == '__main__':
    unittest.main()
