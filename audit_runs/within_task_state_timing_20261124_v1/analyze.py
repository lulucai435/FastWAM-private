"""Scene-paired SR, intervention timing, and measured rollout costs for the frozen donor experiment."""
import itertools
import os
from collections import Counter
from pathlib import Path

from common import ROOT, cases, episode_path, pair_path, protocol, read, sha, write

ARMS = ('fixed97', 'acquire_once', 'yoked_once')
PAIRS = (('fixed97', 'acquire_once'), ('fixed97', 'yoked_once'), ('yoked_once', 'acquire_once'))


def ratio(value, count):
    return value / count if count else None


def episode_metrics(row):
    plans = row['plans']
    assert row['replans'] == len(plans) > 0
    high = []
    for i, plan in enumerate(plans):
        assert plan['planning_index'] == i
        assert plan['budget'] in (97, 165) and plan['budget'] == plan['layer_calls']
        assert plan['shadow_extra_layer_calls'] == 0
        if plan['budget'] == 165:
            high.append(i)
    assert len(high) <= 1 and bool(high) == row['triggered']
    actual = high[0] if high else None
    assert actual == row['trigger_plan'] and actual != 0
    assert row['total_layer_calls'] == 97 * len(plans) + 68 * len(high)
    result = {key: row[key] for key in (
        'scene_seed', 'pair_sha256', 'success', 'replans', 'steps', 'total_layer_calls',
        'warmup_ms', 'rollout_wall_s', 'total_selection_and_model_ms', 'total_selector_ms',
        'diagnostic_io_ms', 'video_path')}
    result['actual_plan'] = actual + 1 if actual is not None else None
    result['actual_upgrade_count'] = len(high)
    if row['case']['arm'] == 'fixed97':
        assert actual is None
        first = next((p for p in plans if p['decision']['eligible']['acquire_once']), None)
        result['shadow_acquire_plan'] = first['planning_index'] + 1 if first else None
    elif row['case']['arm'] == 'yoked_once':
        assigned = row['scheduled_index0']
        assert assigned is None or isinstance(assigned, int) and assigned > 0
        result['assigned_plan'] = assigned + 1 if assigned is not None else None
        assert actual == (assigned if assigned is not None and assigned < len(plans) else None)
        assert row['donor_scene_id'] == row['case']['donor_scene_id']
    return result


def verify_prefix(left, right):
    """Until budgets first differ, compare both inputs and actions, including the last shared input."""
    assert (left['scene_seed'], left['pair_sha256']) == (right['scene_seed'], right['pair_sha256'])
    for a, b in zip(left['plans'], right['plans']):
        assert a['input_sha256'] == b['input_sha256'], 'same-prefix plan input changed'
        assert a['stage_observation_sha256'] == b['stage_observation_sha256'], 'same-prefix physical state changed'
        if a['budget'] != b['budget']:
            return
        assert a['action_sha256'] == b['action_sha256'], 'same-budget action changed'
    assert (left['replans'], left['success'], left['steps']) == (right['replans'], right['success'], right['steps'])


def compare(scenes, reference, intervention):
    paired = [(s['arms'][reference], s['arms'][intervention]) for s in scenes]
    wins = sum(not a['success'] and b['success'] for a, b in paired)
    losses = sum(a['success'] and not b['success'] for a, b in paired)
    return dict(reference=reference, intervention=intervention, pairs=len(paired), rescues=wins,
                harms=losses, both_success=sum(a['success'] and b['success'] for a, b in paired),
                both_fail=sum(not a['success'] and not b['success'] for a, b in paired),
                sr_delta=ratio(wins - losses, len(paired)),
                mean_wall_seconds_delta=ratio(sum(b['rollout_wall_s'] - a['rollout_wall_s'] for a, b in paired), len(paired)))


def histogram(values):
    return dict(sorted(Counter('未触发' if v is None else str(v) for v in values).items()))


def summarize_group(scenes):
    complete = [s for s in scenes if all(s['arms'].values())]
    summary = {}
    for arm in ARMS:
        rows = [s['arms'][arm] for s in complete]
        count = len(rows)
        total_plans = sum(x['replans'] for x in rows)
        calls = sum(x['total_layer_calls'] for x in rows)
        upgrades = sum(x['actual_upgrade_count'] for x in rows)
        successes = sum(x['success'] for x in rows)
        summary[arm] = dict(success=successes, n=count, sr=ratio(successes, count), upgrades=upgrades,
            upgrade_rate=ratio(upgrades, count), high_plan_distribution=histogram(x['actual_plan'] for x in rows),
            plans=total_plans, calls=calls, extra_calls_given_realized_plan_count=68 * upgrades,
            calls_per_plan=ratio(calls, total_plans), calls_per_rollout=ratio(calls, count),
            mean_wall_s=ratio(sum(x['rollout_wall_s'] for x in rows), count),
            mean_selector_model_s=ratio(sum(x['total_selection_and_model_ms'] for x in rows), 1000 * count),
            mean_selector_ms_per_plan=ratio(sum(x['total_selector_ms'] for x in rows), total_plans),
            mean_warmup_s=ratio(sum(x['warmup_ms'] for x in rows), 1000 * count),
            mean_diagnostic_io_s=ratio(sum(x['diagnostic_io_ms'] for x in rows), 1000 * count))
    both = [s for s in complete if all(s['arms'][arm]['actual_plan'] is not None for arm in ARMS[1:])]
    distances = [abs(s['arms']['acquire_once']['actual_plan'] - s['arms']['yoked_once']['actual_plan']) for s in both]
    different = [s for s, d in zip(both, distances) if d]
    shadow = [s['arms']['fixed97']['shadow_acquire_plan'] for s in scenes if s['arms']['fixed97'] is not None]
    return dict(expected_scenes=len(scenes), complete_scenes=len(complete), arms=summary,
        observed_baseline_shadow_plans=histogram(shadow),
        paired=[compare(complete, *pair) for pair in PAIRS],
        assigned_yoked_plans=histogram(s['arms']['yoked_once']['assigned_plan'] for s in complete),
        neither_upgraded=sum(all(s['arms'][arm]['actual_plan'] is None for arm in ARMS[1:]) for s in complete),
        only_one_upgraded=sum(sum(s['arms'][arm]['actual_upgrade_count'] for arm in ARMS[1:]) == 1 for s in complete),
        assigned_after_end=sum(s['arms']['yoked_once']['assigned_plan'] is not None and
                               s['arms']['yoked_once']['actual_plan'] is None for s in complete),
        both_upgraded=len(both), same_plan=sum(d == 0 for d in distances), one_plan_apart=sum(d == 1 for d in distances),
        at_least_two_plans_apart=sum(d >= 2 for d in distances),
        equal_dose_different_time=compare(different, 'yoked_once', 'acquire_once'),
        different_time_scenes=[(s['task'], s['scene_id']) for s in different])


def build_result(config, specs, episodes):
    lookup = {(r['task'], r['canonical_scene_id'], r['case']['arm']): r for r in episodes}
    assert len(lookup) == len(episodes)
    declared = {(c['task'], c['scene_id'], c['arm']): c for cc in specs.values() for c in cc}
    assert set(lookup) <= set(declared) and len(declared) == config['maximum_rollouts']
    metrics = {key: episode_metrics(row) for key, row in lookup.items()}
    scenes = []
    for task in config['tasks']:
        ids = sorted(c['scene_id'] for c in specs[task] if c['arm'] == 'fixed97')
        donors = [declared[task, i, 'yoked_once']['donor_scene_id'] for i in ids]
        assert sorted(donors) == ids and all(a != b for a, b in zip(ids, donors))
        for i, donor in zip(ids, donors):
            rows = {arm: metrics.get((task, i, arm)) for arm in ARMS}
            low, state, timed = (rows[arm] for arm in ARMS)
            if state:
                assert low and state['actual_plan'] == low['shadow_acquire_plan']
            if timed:
                donor_row = metrics[task, donor, 'fixed97']
                assert low and donor_row['shadow_acquire_plan'] == timed['assigned_plan']
            for a, b in itertools.combinations((lookup[task, i, arm] for arm in ARMS if rows[arm]), 2):
                verify_prefix(a, b)
            scenes.append(dict(task=task, scene_id=i, donor_scene_id=donor,
                               band=declared[task, i, 'fixed97']['perturbation']['band'], arms=rows))
    full = summarize_group(scenes)
    n = len(lookup)
    expected = len(declared)
    return dict(status='complete' if n == expected else 'partial', completed_rollouts=n,
                pending_cases=expected - n, expected_rollouts=expected, complete_scenes=full['complete_scenes'],
                expected_scenes=len(scenes), arm_progress={a: sum(key[2] == a for key in lookup) for a in ARMS},
                overall=full, by_task={t: summarize_group([s for s in scenes if s['task'] == t]) for t in config['tasks']},
                by_task_and_band={f'{t}/{b}': summarize_group([s for s in scenes if (s['task'], s['band']) == (t, b)])
                                  for t, b in sorted({(s['task'], s['band']) for s in scenes})}, scenes=scenes)


def report(result):
    def f(v):
        return '—' if v is None else f'{v:.2f}'
    n = result['complete_scenes']
    rows = ['# 新初始场景的状态触发与同任务时刻配对实验', '',
            f"已完成 {result['completed_rollouts']}/{result['expected_rollouts']} 条 rollout，三种预算方案均完成的初始场景为 {n}/{result['expected_scenes']} 个。",
            '', '三种方案都在同一初始场景重建。每次升级仅多计算 68 个动作层。状态组读取当前模拟器位姿。定时组使用同任务另一预先指定场景在固定 97 分支首次满足同一规则的 plan，保留供体始终未满足规则的情况。下表只使用三个分支均完成的场景，包含所有未触发和提前结束的轨迹。',
            '', '|任务|方案|成功/场景|升级/场景|calls/plan|calls/rollout|选择器+模型 秒/rollout|实测 wall 秒/rollout|',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    groups = {'全部': result['overall'], **result['by_task']}
    for name, group in groups.items():
        for arm, stats in group['arms'].items():
            rows.append(f"|{name}|{arm}|{stats['success']}/{stats['n']}|{stats['upgrades']}/{stats['n']}|"
                        f"{f(stats['calls_per_plan'])}|{f(stats['calls_per_rollout'])}|{f(stats['mean_selector_model_s'])}|{f(stats['mean_wall_s'])}|")
    rows.extend(['', '|任务|对照 → 比较|场景|救回|原成功变失败|SR 差（百分点）|wall 差（秒/场景）|',
                 '|---|---|---:|---:|---:|---:|---:|'])
    for name, group in groups.items():
        for p in group['paired']:
            change = f(100 * p['sr_delta']) if p['pairs'] else '—'
            rows.append(f"|{name}|{p['reference']} → {p['intervention']}|{p['pairs']}|{p['rescues']}|{p['harms']}|{change}|{f(p['mean_wall_seconds_delta'])}|")
    rows.extend(['', '## 实际升级时刻的分离程度', '',
                 '|任务/初始距离|配齐/预定|固定97轨迹影子触发分布（plan 从1起）|都升：同一plan|都升：相差1|都升：相差≥2|仅一方升级|双方未升|',
                 '|---|---:|---|---:|---:|---:|---:|---:|'])
    for name, g in {**groups, **result['by_task_and_band']}.items():
        rows.append(f"|{name}|{g['complete_scenes']}/{g['expected_scenes']}|{g['observed_baseline_shadow_plans']}|"
                    f"{g['same_plan']}|{g['one_plan_apart']}|{g['at_least_two_plans_apart']}|{g['only_one_upgraded']}|{g['neither_upgraded']}|")
    group = result['overall']
    p = group['equal_dose_different_time']
    rows.extend(['', f"两个干预分支均实际升级一次且时刻不同的 {p['pairs']} 个场景中，状态组相对定时组救回 {p['rescues']} 条，原成功变失败 {p['harms']} 条。该子集按执行后的实际时刻划分，策略总体比较使用上方完整场景。",
                 '', f"指派时刻晚于轨迹终点的定时分支有 {group['assigned_after_end']} 条。完整数据中两组具有相同的预定时刻分布，提前结束可使实际升级次数不同。每个时刻分布只在同一任务内配对，供体联系会使场景间的比较相关。",
                 '', '旧位置扰动实验两任务共 12 个场景，状态触发集中在第 3–5 次 plan。本轮只有升级时刻实际不同的场景能区分两个时机。逐场景预定供体、时刻和视频路径见 RESULTS.json。',
                 '', 'wall 时间包括模拟器、首次预热和诊断写盘。选择器与模型的计时及预热、诊断时间在 RESULTS.json 中分别保留。单机执行顺序和轨迹提前结束都会影响耗时。',
                 '', '当前分支进度 ' + '，'.join(f'{a} {v}' for a, v in result['arm_progress'].items()) + '。', ''])
    return '\n'.join(rows)


def analyze():
    config = protocol()
    specs = {task: cases(task) for task in config['tasks']}
    manifest = ROOT / 'MANIFEST.json'
    digest = sha(manifest) if manifest.exists() else None
    episodes = []
    for task, task_specs in specs.items():
        for spec in task_specs:
            index = spec['case_id']
            path = episode_path(task, 'search', index)
            if path.exists():
                row = read(path)
                assert digest and row['manifest_sha256'] == digest and row['case'] == spec
                assert (row['task'], row['episode_id'], row['canonical_scene_id']) == (task, index, spec['scene_id'])
                assert row['pair_sha256'] == sha(pair_path(task, index))
                episodes.append(row)
    result = build_result(config, specs, episodes)
    result['manifest_sha256'] = digest
    out = ROOT / 'results'
    write(out / 'RESULTS.json', result)
    target = out / 'REPORT_ZH.md'
    tmp = target.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(report(result))
    tmp.replace(target)
    return result


if __name__ == '__main__':
    value = analyze()
    print(value['completed_rollouts'], '/', value['expected_rollouts'])
