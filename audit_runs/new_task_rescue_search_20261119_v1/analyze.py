"""Incremental accounting for repeated windows on selected failed dev scenes."""
from collections import defaultdict

from common import ROOT, cases, protocol, write, sha, load_episode, load_source_episode
from event_summary import summarize_events


def scene_key(row):
    return row['task'], int(row['canonical_scene_id'])


def window(spec):
    start, width = spec['start'], spec['width']
    assert isinstance(start, int) and not isinstance(start, bool) and start >= 0
    assert isinstance(width, int) and not isinstance(width, bool) and width in (1, 2, 4)
    return start, width


def expected_budget(spec, index):
    if spec['arm'] in ('fixed97', 'fixed165'):
        return {'fixed97': 97, 'fixed165': 165}[spec['arm']]
    assert spec['kind'] == 'window' and spec['arm'] == 'window165'
    start, width = window(spec)
    return 165 if start <= index < start + width else 97


def actual_calls(row):
    plans = row['plans']
    assert row['replans'] == len(plans) > 0
    for index, plan in enumerate(plans):
        assert plan['planning_index'] == index
        assert plan['budget'] == plan['layer_calls'] == expected_budget(row['case'], index)
        assert plan['shadow_extra_layer_calls'] == 0
    result = sum(plan['layer_calls'] for plan in plans)
    assert result == row['total_layer_calls']
    if 'requested_window' in row:
        start, width = window(row['case'])
        assert row['requested_window'] == dict(start=start, width=width, end_exclusive=start + width)
    if 'executed_high_plan_indices0' in row:
        assert row['executed_high_plan_indices0'] == [i for i, p in enumerate(plans) if p['budget'] == 165]
    if 'incremental_calls_over97_same_length' in row:
        assert row['incremental_calls_over97_same_length'] == result - 97 * len(plans)
    if 'high_plans' in row:
        assert row['high_plans'] == sum(p['budget'] == 165 for p in plans)
    return result


def timing_summary(rows):
    keys = ('total_selection_and_model_ms', 'total_planning_ms', 'total_selector_ms',
            'total_observer_ms', 'total_controller_ms', 'diagnostic_io_ms',
            'rollout_wall_s', 'warmup_ms')
    result = {}
    for key in keys:
        values = [row[key] for row in rows if row.get(key) is not None]
        result[key] = dict(measured_rollouts=len(values), total=sum(values) if values else None,
                           mean=sum(values) / len(values) if values else None)
    return result


def accounting(row):
    calls = actual_calls(row)
    plans = row['plans']
    high = [i + 1 for i, p in enumerate(plans) if p['budget'] == 165]
    longest, current = 0, 0
    for p in plans:
        current = current + 1 if p['budget'] == 165 else 0
        longest = max(longest, current)
    high_times = [p['wall_ms'] for p in plans if p['budget'] == 165 and p.get('wall_ms') is not None]
    return dict(replans=len(plans), actual_layer_calls=calls,
                actual_calls_per_plan=calls / len(plans), actual_high_plans=len(high),
                actual_high_plan_numbers1=high,
                actual_extra_calls_above97_on_same_plan_count=68 * len(high),
                maximum_budget_reached=max(p['budget'] for p in plans),
                maximum_consecutive165_plans=longest,
                high_budget_model_ms=sum(high_times) if len(high_times) == len(high) else None,
                high_budget_model_time_measured_plans=len(high_times),
                duration_unit='executed inference plans; model ms excludes simulator/action execution')


def scene_specs(config, case_map):
    assert set(config['tasks']) == set(case_map)
    grouped = defaultdict(list)
    for task in config['tasks']:
        assert case_map[task], task
        seen_windows = set()
        for index, spec in enumerate(case_map[task]):
            assert spec['case_id'] == index and spec['task'] == task
            assert spec['kind'] == 'window' and spec['arm'] == 'window165'
            start, width = window(spec)
            key = task, int(spec['scene_id'])
            assert (key, start, width) not in seen_windows, 'Duplicate declared window'
            seen_windows.add((key, start, width))
            if grouped[key]:
                first = grouped[key][0]
                for field in ('scene_seed', 'pair_sha256', 'pair_path', 'source_control',
                              'source_high', 'source_control_case_id', 'control_index'):
                    assert spec[field] == first[field], field
            assert spec['control_index'] == spec['source_control_case_id']
            grouped[key].append(spec)
    assert sum(map(len, case_map.values())) == config['maximum_rollouts']
    return grouped


def assert_source_identity(row, spec, arm):
    assert row['task'] == spec['task'] and row['canonical_scene_id'] == spec['scene_id']
    assert row['scene_seed'] == spec['scene_seed'] and row['pair_sha256'] == spec['pair_sha256']
    assert row['case']['arm'] == arm
    if arm == 'fixed97':
        assert row['episode_id'] == spec['source_control_case_id']
    assert not row['success'], 'This declared cohort requires both frozen source arms to have failed'
    actual_calls(row)


def baseline_brief(row, source):
    return dict(source=source, source_episode_id=row['episode_id'], success=bool(row['success']),
                steps=row.get('steps'), failure_reason=row.get('failure_reason'),
                video_path=row.get('video_path'), budget=accounting(row),
                physical_event_summary=summarize_events(row))


def window_result(spec, row, low, high):
    start, width = window(spec)
    planned = dict(start_plan1=start + 1, end_plan1=start + width, high_plans=width,
                   additional_calls_if_fully_reached=68 * width,
                   budget165_calls_if_fully_reached=165 * width,
                   window_kind='single_upgrade' if width == 1 else 'consecutive_upgrades')
    result = dict(case_id=spec['case_id'], name=spec['name'], planned_window=planned,
                  status='pending' if row is None else 'completed',
                  success=None, rescued_relative_to_source97=None,
                  improved_relative_to_source165=None, actual=None,
                  reached_window=None, completed_planned_window=None)
    if row is None:
        return result
    actual = accounting(row)
    reached = actual['actual_high_plans'] > 0
    if not reached:
        for field in ('success', 'steps', 'replans'):
            assert row[field] == low[field], 'Unreached intervention must reproduce source97 outcome'
    result.update(success=bool(row['success']),
                  rescued_relative_to_source97=bool(row['success'] and not low['success']),
                  improved_relative_to_source165=bool(row['success'] and not high['success']),
                  actual=actual, reached_window=reached,
                  completed_planned_window=actual['actual_high_plans'] == width,
                  success_without_executed_upgrade=bool(row['success'] and not reached),
                  actual_total_calls_difference_vs_source97=actual['actual_layer_calls'] - actual_calls(low),
                  actual_total_calls_difference_vs_source165=actual['actual_layer_calls'] - actual_calls(high),
                  steps=row.get('steps'), failure_reason=row.get('failure_reason'),
                  video_path=row.get('video_path'), first_divergence=row.get('first_divergence'),
                  physical_event_summary=summarize_events(row))
    return result


def build_result(config, case_map, episodes, source_episodes, manifest=None):
    specs = scene_specs(config, case_map)
    lookup = {(row['task'], row['episode_id']): row for row in episodes}
    assert len(lookup) == len(episodes), 'Duplicate completed case'
    declared = {(task, spec['case_id']): spec for task, rows in case_map.items() for spec in rows}
    for key, row in lookup.items():
        assert key in declared and row['case'] == declared[key]
        spec = declared[key]
        assert row['canonical_scene_id'] == spec['scene_id']
        assert row['scene_seed'] == spec['scene_seed'] and row['pair_sha256'] == spec['pair_sha256']
        actual_calls(row)
    sources = {(*scene_key(row), row['case']['arm']): row for row in source_episodes}
    assert len(sources) == len(source_episodes), 'Duplicate source scene/arm'
    assert set(sources) == {(*key, arm) for key in specs for arm in ('fixed97', 'fixed165')}
    scenes = []
    for (task, scene), task_specs in specs.items():
        first = task_specs[0]
        low, high = (sources[task, scene, arm] for arm in ('fixed97', 'fixed165'))
        assert_source_identity(low, first, 'fixed97')
        assert_source_identity(high, first, 'fixed165')
        windows = [window_result(spec, lookup.get((task, spec['case_id'])), low, high) for spec in task_specs]
        completed = [w for w in windows if w['status'] == 'completed']
        successful = [w for w in completed if w['success']]
        rescued = [w for w in successful if w['reached_window']]
        planned_coverage = sorted({i for w in successful for i in
                                   range(w['planned_window']['start_plan1'], w['planned_window']['end_plan1'] + 1)})
        actual_coverage = sorted({i for w in successful for i in w['actual']['actual_high_plan_numbers1']})
        dose = {}
        for width in sorted({s['width'] for s in task_specs}):
            matching = [w for w in windows if w['planned_window']['high_plans'] == width]
            finished = [w for w in matching if w['status'] == 'completed']
            dose[str(width)] = dict(expected_windows=len(matching), completed_windows=len(finished),
                successful_windows=sum(w['success'] for w in finished),
                actual_upgraded_plans=sum(w['actual']['actual_high_plans'] for w in finished),
                actual_extra_calls_above97_on_same_plan_count=sum(
                    w['actual']['actual_extra_calls_above97_on_same_plan_count'] for w in finished),
                actual_total_layer_calls=sum(w['actual']['actual_layer_calls'] for w in finished))
        scenes.append(dict(task=task, scene_id=scene, scene_seed=first['scene_seed'],
            pair_sha256=first['pair_sha256'],
            source_baselines={'fixed97': baseline_brief(low, first['source_control']),
                              'fixed165': baseline_brief(high, first['source_high'])},
            expected_windows=len(windows), completed_windows=len(completed),
            pending_windows=len(windows) - len(completed),
            search_complete=len(completed) == len(windows),
            successful_window_count=len(successful), scene_rescued_with_executed_upgrade=bool(rescued),
            minimum_tested_successful_upgrade_count=(min(w['actual']['actual_high_plans'] for w in rescued)
                                                     if rescued else None),
            minimum_tested_successful_planned_width=(min(w['planned_window']['high_plans'] for w in rescued)
                                                     if rescued else None),
            successful_window_case_ids=[w['case_id'] for w in successful],
            successful_planned_window_coverage_plan1=planned_coverage,
            successful_executed_upgrade_coverage_plan1=actual_coverage,
            coverage_interpretation='Union of tested successful windows, not causal plan attribution or proof of an optimum',
            budget_by_planned_width=dose, windows=windows))
    expected = config['maximum_rollouts']
    complete = len(episodes) == expected
    return dict(status='complete' if complete else 'running_or_prepared', manifest_sha256=manifest,
        completed_rollouts=len(episodes), expected_rollouts=expected, pending_cases=expected - len(episodes),
        selected_development_scenes=len(specs), source_baseline_records=len(source_episodes),
        complete_scene_searches=sum(s['search_complete'] for s in scenes),
        scenes_with_observed_rescue=sum(s['scene_rescued_with_executed_upgrade'] for s in scenes),
        independent_unit='Selected canonical development scene; repeated windows are not independent scenes',
        scenes=scenes,
        new_window_compute=dict(total_actual_layer_calls=sum(actual_calls(r) for r in episodes),
             total_actual_high_plans=sum(accounting(r)['actual_high_plans'] for r in episodes),
             total_extra_calls_above97_on_same_plan_count=sum(
                 accounting(r)['actual_extra_calls_above97_on_same_plan_count'] for r in episodes)),
        timing_diagnostics=dict(scope='All completed new windows; diagnostic only, not deployment speedup',
                                measurements=timing_summary(episodes)),
        limits=[
            'These development scenes were selected after observing failure of both source fixed97 and fixed165.',
            'The declared windows repeat the same selected scenes; no independent-scene success rate or population improvement is estimated.',
            'Every declared window runs even after rescue; pending windows are unknown, never failures.',
            'Canonical scene, instruction, setup RNG and rollout RNG are reused; no new expert admission is allowed.',
            'Source episode and canonical file SHA256 identities are checked; source files are never rewritten.',
            'Minimum tested successful upgrade count describes completed tests only, not the true minimum or an optimal policy.',
            'Successful window coverage is descriptive and does not assign causality to individual plans.',
            'Scored actual calls exclude warmup. A changed rollout length changes total calls separately from the 68 calls per upgrade.',
            'Physics is observed at pre-plan boundaries; missing events and post-final-plan events remain unobserved.',
            'SAPIEN contact candidates can have positive separation and zero impulse; contact presence alone is not verified load-bearing contact.',
            'Fixed order, warmup and diagnostic I/O prevent runtime measurements from proving deployment acceleration.'])


def render_report(result):
    def value(number):
        return '—' if number is None else str(number)
    lines = ['# 新任务已失败场景的局部预算救回搜索', '',
        f"状态：{result['status']}。已完成 **{result['completed_rollouts']}/{result['expected_rollouts']}** 个窗口；"
        f"待完成 **{result['pending_cases']}**。", '',
        f"仅有 **{result['selected_development_scenes']} 个按既有失败结果选中的开发 scene**，"
        f"读取 {result['source_baseline_records']} 条既有 fixed97/fixed165 结果作为说明。"
        '窗口是同一 scene 的重复试验，不能当作独立场景，也不据此声称 SR 提升。', '',
        '每个窗口从同一 canonical scene、setup RNG、instruction 和 rollout RNG 重建；'
        '不运行新专家准入。仅窗口内为 165，其余为 97；找到成功窗口后仍完成全部计划。', '',
        '所有 plan 位置从 **1** 起。每次实际升级增加 **68 calls**；单次、连续 2 次、连续 4 次'
        '完整到达时分别增加 **68 / 136 / 272 calls**。总 rollout calls 还受实际计划次数影响。', '']
    for scene in result['scenes']:
        lines += [f"## {scene['task']} / canonical scene {scene['scene_id']}", '',
            f"源 seed：{scene['scene_seed']}。窗口完成 {scene['completed_windows']}/{scene['expected_windows']}；"
            f"已观测成功窗口 {scene['successful_window_count']}。", '',
            '| 既有源分支 | 源 case | 结果 | plans | 实测总 calls | 165 次数 / 最长连续计划数 |',
            '|---|---:|---|---:|---:|---:|']
        for arm, row in scene['source_baselines'].items():
            b = row['budget']
            lines.append(f"| {arm} | {row['source_episode_id']} | {'成功' if row['success'] else '失败'} | "
                         f"{b['replans']} | {b['actual_layer_calls']} | "
                         f"{b['actual_high_plans']} / {b['maximum_consecutive165_plans']} |")
        lines += ['', '| 新 case | 计划升级 plan | 计划次数 / 额外 calls | 实际到达 | 结果 | 实际 plans / 总 calls | 实际升级 / 额外 calls | 最长连续165 plans |',
                  '|---:|---|---:|---|---|---:|---:|---:|']
        for row in scene['windows']:
            p, a = row['planned_window'], row['actual']
            positions = str(p['start_plan1']) if p['high_plans'] == 1 else f"{p['start_plan1']}–{p['end_plan1']}"
            if a is None:
                reached, outcome, cost, dose, longest = '待运行', 'pending', '—', '—', '—'
            else:
                reached = ('全部到达' if row['completed_planned_window'] else
                           '部分到达' if row['reached_window'] else '未到达')
                outcome = '救回' if row['rescued_relative_to_source97'] and row['reached_window'] else ('成功（无实际升级）' if row['success'] else '失败')
                cost = f"{a['replans']} / {a['actual_layer_calls']}"
                dose = f"{a['actual_high_plans']} / {a['actual_extra_calls_above97_on_same_plan_count']}"
                longest = a['maximum_consecutive165_plans']
            lines.append(f"| {row['case_id']} | {positions} | {p['high_plans']} / "
                         f"{p['additional_calls_if_fully_reached']} | {reached} | {outcome} | {cost} | {dose} | {longest} |")
        lines += ['', f"最小**已测试成功**实际升级次数：{value(scene['minimum_tested_successful_upgrade_count'])}；"
                  f"对应最小已测试成功计划窗口宽度：{value(scene['minimum_tested_successful_planned_width'])}。"
                  '未观测到成功时记为未知，不能推断不存在救回窗口。', '',
                  f"成功窗口覆盖的计划位置：{scene['successful_planned_window_coverage_plan1']}；"
                  f"成功运行中实际升级位置并集：{scene['successful_executed_upgrade_coverage_plan1']}。"
                  '这是已测试覆盖，不是最优性证明，也不能归因到单个位置。', '',
                  '| 计划窗口宽度 | 完成 / 计划窗口数 | 成功窗口数 | 实际升级总次数 | 实际额外 calls | 实际 rollout 总 calls |',
                  '|---:|---:|---:|---:|---:|---:|']
        for width, dose in scene['budget_by_planned_width'].items():
            lines.append(f"| {width} | {dose['completed_windows']} / {dose['expected_windows']} | "
                         f"{dose['successful_windows']} | {dose['actual_upgraded_plans']} | "
                         f"{dose['actual_extra_calls_above97_on_same_plan_count']} | {dose['actual_total_layer_calls']} |")
        lines.append('')
    lines += ['完整的逐窗口视频路径、源文件路径与 SHA、物理事件、最高预算实际模型耗时、'
              '实际 calls 对两条源 baseline 的差值及独立的时间诊断见 RESULTS.json。'
              '最高预算持续时间以已执行规划次数计；模型毫秒数不包含仿真动作执行时间。', '',
              '物理状态只在 plan 前采样；可能漏掉短暂接触和最终计划后的事件。'
              'SAPIEN 接触候选可能仍有正间距且冲量为零，接触记录不能单独证明受力接触。'
              '固定运行顺序、warmup 和诊断 I/O 会影响耗时，本搜索不证明部署加速。', '']
    return '\n'.join(lines)


def analyze():
    config = protocol()
    case_map = {task: cases(task) for task in config['tasks']}
    manifest = sha(ROOT / 'MANIFEST.json') if (ROOT / 'MANIFEST.json').exists() else None
    episodes, sources, seen = [], [], set()
    for task, declared in case_map.items():
        for spec in declared:
            key = task, int(spec['scene_id'])
            if key not in seen:
                sources.extend(load_source_episode(task, spec['case_id'], which=which)
                               for which in ('source_control', 'source_high'))
                seen.add(key)
            row = load_episode(task, 'search', spec['case_id'])
            if row is not None:
                assert manifest is not None and row['manifest_sha256'] == manifest
                episodes.append(row)
    result = build_result(config, case_map, episodes, sources, manifest)
    write(ROOT / 'results/RESULTS.json', result)
    (ROOT / 'results/REPORT_ZH.md').write_text(render_report(result))
    return result


if __name__ == '__main__':
    result = analyze()
    print(result['status'], result['completed_rollouts'], '/', result['expected_rollouts'],
          'pending', result['pending_cases'])
