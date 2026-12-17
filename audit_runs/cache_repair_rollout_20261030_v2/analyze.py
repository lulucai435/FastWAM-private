"""Paired closed-loop evaluation of the two frozen cache-repair schedules.

Missing episodes are never converted to failures or silently dropped from the
formal result. Partial results use a separate directory and explicit coverage.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
METHODS = ('restore1_cg', 'exchange1_cg')
COMPARISON_METHODS = ('full_cg', 'global50_cg', 'global60_cg', *METHODS)
BOOTSTRAP_REPEATS = 10000
BOOTSTRAP_SEED = 20261029
TIMING_LIMITATION = ('Planning times describe the actual rollouts, including graph copies but '
                    'excluding warmup, preprocessing and simulation. Historical baselines ran '
                    'in other allocations, and policy trajectories and replan counts differ. '
                    'These are not controlled same-GPU speedup measurements.')


def numeric_summary(values):
    values = np.asarray(values, dtype=np.float64)
    assert values.ndim == 1 and np.isfinite(values).all()
    if not len(values):
        return dict(count=0, mean=None, median=None, p95=None, total=0.)
    return dict(count=len(values), mean=float(values.mean()),
                median=float(np.median(values)), p95=float(np.quantile(values, .95)),
                total=float(values.sum()))


def method_summary(rows, tasks, expected_per_task):
    """Use all available rows, while withholding a formal macro SR if incomplete."""
    assert len({(r['task'], r['episode_id']) for r in rows}) == len(rows)
    assert all(r['task'] in tasks for r in rows)
    per_task = []
    for task in tasks:
        selected = [r for r in rows if r['task'] == task]
        assert len(selected) <= expected_per_task
        count = len(selected)
        wins = sum(bool(r['success']) for r in selected)
        per_task.append(dict(task=task, episodes=count, expected_episodes=expected_per_task,
                             complete=count == expected_per_task, successes=wins,
                             sr=wins / count if count else None))
    complete = all(row['complete'] for row in per_task)
    plans = [p for row in rows for p in row['plans']]
    walls = [float(p['wall_ms']) for p in plans]
    assert all(value > 0 for value in walls)
    episode_walls = [float(np.mean([p['wall_ms'] for p in r['plans']])) for r in rows]
    observed_rates = [row['sr'] for row in per_task if row['sr'] is not None]
    successes = sum(bool(r['success']) for r in rows)
    return dict(
        complete=complete, episodes=len(rows), expected_episodes=len(tasks) * expected_per_task,
        successes=successes, observed_pooled_sr=successes / len(rows) if rows else None,
        macro_sr=float(np.mean(observed_rates)) if complete else None,
        observed_task_macro_sr=float(np.mean(observed_rates)) if observed_rates else None,
        observed_tasks=len(observed_rates), per_task=per_task,
        planning_calls=len(plans), planning_wall_ms=numeric_summary(walls),
        episode_mean_planning_wall_ms=numeric_summary(episode_walls),
        episode_steps=numeric_summary([r['steps'] for r in rows]),
        episode_replans=numeric_summary([r['replans'] for r in rows]),
        rollout_wall_s=numeric_summary([r['rollout_wall_s'] for r in rows]),
        warmup_ms=numeric_summary([p['warmup_ms'] for p in plans]),
        budget_histogram=dict(sorted(Counter(str(p['budget']) for p in plans).items())),
        layer_calls_histogram=dict(sorted(Counter(str(p['layer_calls']) for p in plans).items())),
        timing_limitations=TIMING_LIMITATION)


def hierarchical_bootstrap(task_deltas, repeats=BOOTSTRAP_REPEATS):
    """Resample tasks, then paired episodes independently within each task draw."""
    task_deltas = [np.asarray(values, dtype=np.float64) for values in task_deltas]
    assert task_deltas and all(v.ndim == 1 and len(v) and np.isfinite(v).all()
                               for v in task_deltas)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    nt = len(task_deltas)
    task_draws = rng.integers(nt, size=(repeats, nt))
    sampled_means = np.empty((repeats, nt), dtype=np.float64)
    for task, values in enumerate(task_deltas):
        positions = np.where(task_draws == task)
        indices = rng.integers(len(values), size=(len(positions[0]), len(values)))
        sampled_means[positions] = values[indices].mean(1)
    values = sampled_means.mean(1)
    return dict(macro_sr_delta=float(np.mean([v.mean() for v in task_deltas])),
                ci95=np.quantile(values, [.025, .975]).tolist(),
                observed_episode_weighted_delta=float(np.concatenate(task_deltas).mean()),
                tasks=nt, paired_episodes=sum(len(v) for v in task_deltas),
                repeats=repeats, seed=BOOTSTRAP_SEED,
                resampling='Tasks, then paired episodes independently within each sampled task',
                sign='Candidate SR minus comparator SR; positive favors candidate',
                multiplicity='Descriptive prespecified comparisons; no multiplicity adjustment')


def paired_comparison(candidate, comparator, rows_by_method, tasks, expected_per_task):
    left = {(r['task'], int(r['episode_id'])): r for r in rows_by_method[candidate]}
    right = {(r['task'], int(r['episode_id'])): r for r in rows_by_method[comparator]}
    per_task, deltas = [], []
    for task in tasks:
        common = [i for i in range(expected_per_task) if (task, i) in left and (task, i) in right]
        wins = losses = both_success = both_failure = 0
        task_delta = []
        for i in common:
            a, b = left[task, i], right[task, i]
            assert (a['scene_seed'], a['pair_sha256']) == (b['scene_seed'], b['pair_sha256']), (task, i)
            av, bv = int(a['success']), int(b['success'])
            task_delta.append(av - bv)
            wins += av == 1 and bv == 0
            losses += av == 0 and bv == 1
            both_success += av == 1 and bv == 1
            both_failure += av == 0 and bv == 0
        if common:
            deltas.append(np.asarray(task_delta, dtype=float))
        per_task.append(dict(task=task, paired_episodes=len(common), episode_ids=common,
                             missing_episode_ids=[i for i in range(expected_per_task) if i not in common],
                             sr_delta=float(np.mean(task_delta)) if common else None,
                             candidate_only_success=int(wins), comparator_only_success=int(losses),
                             both_success=int(both_success), both_failure=int(both_failure)))
    complete = all(v['paired_episodes'] == expected_per_task for v in per_task)
    result = dict(candidate=candidate, comparator=comparator, complete=complete,
                  expected_paired_episodes=len(tasks) * expected_per_task,
                  paired_episodes=sum(v['paired_episodes'] for v in per_task),
                  missing_tasks=[v['task'] for v in per_task if not v['paired_episodes']],
                  incomplete_tasks=[v['task'] for v in per_task if v['paired_episodes'] != expected_per_task],
                  candidate_only_success=sum(v['candidate_only_success'] for v in per_task),
                  comparator_only_success=sum(v['comparator_only_success'] for v in per_task),
                  both_success=sum(v['both_success'] for v in per_task),
                  both_failure=sum(v['both_failure'] for v in per_task), per_task=per_task,
                  uncertainty=hierarchical_bootstrap(deltas) if deltas else None,
                  interpretation=('Complete paired comparison' if complete else
                                  'Partial paired subset only; missing episodes/tasks explicitly listed; '
                                  'not the formal full-benchmark result'))
    return result


def build_result(rows_by_method, tasks, n, scope, metadata):
    result = dict(scope=scope, tasks=tasks, episodes_per_task_method=n,
                  expected_new_rollouts=len(tasks) * n * len(METHODS),
                  completed_new_rollouts=sum(len(rows_by_method[m]) for m in METHODS),
                  expected_total_records=len(tasks) * n * len(COMPARISON_METHODS),
                  completed_total_records=sum(map(len, rows_by_method.values())),
                  closed_loop_sr=True, paired_scenes_verified=True,
                  methods={m: method_summary(rows_by_method[m], tasks, n)
                           for m in COMPARISON_METHODS}, comparisons=[], **metadata)
    result['complete'] = all(v['complete'] for v in result['methods'].values())
    result['new_rollouts_complete'] = all(result['methods'][m]['complete'] for m in METHODS)
    for method in METHODS:
        for comparator in ('full_cg', 'global50_cg', 'global60_cg'):
            result['comparisons'].append(paired_comparison(method, comparator, rows_by_method, tasks, n))
    result['comparisons'].append(paired_comparison('exchange1_cg', 'restore1_cg', rows_by_method, tasks, n))
    return result


def fmt(value, percent=False):
    if value is None:
        return '—'
    return f'{value:.2%}' if percent else f'{value:.3f}'


def markdown(result):
    complete = result['complete']
    lines = ['# 缓存关键位置修复：配对闭环 SR 评测', '',
             '**状态：' + ('全部预设新策略与对照均已完整核验。' if complete else
                          '部分结果；存在缺失 episode 或对照，不是最终基准成绩。') + '**', '',
             f"范围 `{result['scope']}`，{len(result['tasks'])} 个任务，每方法每任务计划"
             f" {result['episodes_per_task_method']} 个 episode；新策略完成 "
             f"{result['completed_new_rollouts']}/{result['expected_new_rollouts']}。", '',
             '## 实验与比较边界', '',
             '- `restore1_cg`：G60 恢复第10次去噪的第3动作层，共139次层调用。',
             '- `exchange1_cg`：恢复同一位置，同时省去第5次去噪的第30层，共138次调用。',
             '- 两张调度均来自此前冻结的离线诊断；本轮不重新拟合调度或选择在线预算。',
             '- 使用相同 canonical 初始场景、指令、动作噪声与原评测设置；后续轨迹由各自策略真实执行。',
             '- Full/G50/G60 为严格校验后复用的历史闭环对照。缺失记录不计为失败，不替换初始场景。',
             '- 所有任务参与过原相似度标定；unseen instruction 不代表未见任务。每任务20次是有限样本。',
             '- 配对SR差按任务再按任务内episode重采样；正值表示新策略更好。未作多重比较校正。',
             '- **时延是各自实际轨迹上的描述性统计。历史对照来自不同GPU分配，重规划次数与状态也不同，'
             '不能直接称为严格同机加速比。**', '',
             '## 全部方法结果', '',
             '| 方法 | 完成/计划 | 成功数 | 正式宏SR | 已完成样本SR | 规划均值ms | 规划P95 ms | 平均步数 | 平均重规划数 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for method, entry in result['methods'].items():
        lines.append(f"| {method} | {entry['episodes']}/{entry['expected_episodes']} | {entry['successes']} | "
                     f"{fmt(entry['macro_sr'], True)} | {fmt(entry['observed_pooled_sr'], True)} | "
                     f"{fmt(entry['planning_wall_ms']['mean'])} | {fmt(entry['planning_wall_ms']['p95'])} | "
                     f"{fmt(entry['episode_steps']['mean'])} | {fmt(entry['episode_replans']['mean'])} |")
    lines += ['', '完整性不足时正式宏SR留空；已完成样本SR仅作进度描述，不能跨缺失分布直接比较。', '',
              '## 预设配对比较', '',
              '| 候选 | 对照 | 配对数/计划 | 宏SR差（百分点） | 95%区间（百分点） | 仅候选成功 | 仅对照成功 |',
              '|---|---|---:|---:|---|---:|---:|']
    for comparison in result['comparisons']:
        uncertainty = comparison['uncertainty']
        if uncertainty:
            difference = f"{100 * uncertainty['macro_sr_delta']:+.2f}"
            low, high = uncertainty['ci95']
            interval = f'[{100*low:+.2f}, {100*high:+.2f}]'
        else:
            difference = interval = '—'
        lines.append(f"| {comparison['candidate']} | {comparison['comparator']} | "
                     f"{comparison['paired_episodes']}/{comparison['expected_paired_episodes']} | "
                     f"{difference} | {interval} | {comparison['candidate_only_success']} | "
                     f"{comparison['comparator_only_success']} |")
    if not complete:
        lines += ['', '**配对不足的行仅代表显式列出的共同完成子集；其区间不是最终全部任务的区间。**']
    lines += ['', '## 每任务 SR', '',
              '| 任务 | ' + ' | '.join(COMPARISON_METHODS) + ' |',
              '|---|' + '---:|' * len(COMPARISON_METHODS)]
    for task in result['tasks']:
        values = []
        for method in COMPARISON_METHODS:
            entry = next(v for v in result['methods'][method]['per_task'] if v['task'] == task)
            values.append(f"{entry['successes']}/{entry['episodes']} ({fmt(entry['sr'], True)})"
                          if entry['episodes'] else f"缺失0/{entry['expected_episodes']}")
        lines.append('| ' + task + ' | ' + ' | '.join(values) + ' |')
    lines += ['', '## 耗时与轨迹长度', '',
              '| 方法 | rollout总墙钟秒 | 预热总秒 | 总重规划次数 |',
              '|---|---:|---:|---:|']
    for method, entry in result['methods'].items():
        lines.append(f"| {method} | {entry['rollout_wall_s']['total']:.1f} | "
                     f"{entry['warmup_ms']['total']/1000:.1f} | {entry['planning_calls']} |")
    lines += ['', '规划耗时包括图输入复制和动作CPU返回，排除预处理、预热和仿真。'
              'rollout墙钟按原记录口径，包含交互执行等开销；逐episode和逐任务指标保留在JSON/CSV。', '',
              '## 解释边界', '',
              '离线RMSE下降是否转化为闭环收益，应依据上述配对成功结果判断。'
              '即使平均SR接近G50，有限样本区间仍不足以自动证明等效或无损；本轮未预设非劣效界。'
              '静态修复有效也不构成动态预算、未见任务泛化或WAM特有机制的证据。', '',
              '- [完整数值与缺失清单](RESULTS.json)',
              '- [逐episode结果](EPISODES.csv)',
              '- [来源与校验](PROVENANCE.json)', '']
    return '\n'.join(lines)


def gather(common, tasks, n):
    rows = {m: [] for m in COMPARISON_METHODS}
    missing, files = [], {}
    for method in COMPARISON_METHODS:
        for task in tasks:
            for index in range(n):
                value = common.load_episode(task, method, index)
                if value is None:
                    missing.append(dict(task=task, method=method, episode_id=index))
                else:
                    assert len(value['plans']) == value['replans'] > 0
                    rows[method].append(value)
                    path = common.episode_path(task, method, index)
                    files[str(path)] = common.sha(path)
    return rows, missing, files


def publish(common, out, result, rows, sources):
    out.mkdir(parents=True, exist_ok=True)
    common.write(out / 'RESULTS.json', result)
    (out / 'REPORT_ZH.md').write_text(markdown(result))
    with (out / 'EPISODES.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['task', 'method', 'episode_id', 'scene_seed', 'success', 'steps', 'replans',
                         'mean_model_wall_ms', 'p95_model_wall_ms', 'rollout_wall_s', 'warmup_ms',
                         'pair_sha256', 'video_sha256'])
        for method in COMPARISON_METHODS:
            for row in rows[method]:
                walls = [p['wall_ms'] for p in row['plans']]
                writer.writerow([row['task'], method, row['episode_id'], row['scene_seed'], row['success'],
                                 row['steps'], row['replans'], float(np.mean(walls)), float(np.quantile(walls, .95)),
                                 row['rollout_wall_s'], sum(p['warmup_ms'] for p in row['plans']),
                                 row['pair_sha256'], row['video_sha256']])
    common.write(out / 'PROVENANCE.json', dict(
        manifest_sha256=common.sha(ROOT / 'MANIFEST.json'), analysis_sha256=common.sha(__file__),
        episode_files=sources,
        outputs={name: common.sha(out / name) for name in ('RESULTS.json', 'REPORT_ZH.md', 'EPISODES.csv')},
        timing_warning=TIMING_LIMITATION))
    if result['complete']:
        common.write(out / 'COMPLETE.json', dict(manifest_sha256=common.sha(ROOT / 'MANIFEST.json'),
                     files={name: common.sha(out / name) for name in
                            ('RESULTS.json', 'REPORT_ZH.md', 'EPISODES.csv', 'PROVENANCE.json')}))


def analyze_scope(common, tasks, n, scope):
    rows, missing, sources = gather(common, tasks, n)
    protocol = common.read(ROOT / 'PROTOCOL.json')
    result = build_result(rows, tasks, n, scope, dict(
        manifest_sha256=common.sha(ROOT / 'MANIFEST.json'),
        schedules_sha256=common.sha(common.CLIFF / 'SCHEDULES.json'),
        parent_manifest_sha256=common.sha(common.PARENT / 'MANIFEST.json'),
        global60_manifest_sha256=common.sha(common.GLOBAL60 / 'MANIFEST.json'),
        missing_records=missing, limitations=protocol.get('limitations', []),
        timing=protocol.get('timing', TIMING_LIMITATION)))
    return result, rows, sources


def self_test():
    def row(task, i, success):
        return dict(task=task, episode_id=i, scene_seed=i, pair_sha256=f'{task}-{i}',
                    success=bool(success), plans=[dict(wall_ms=2., warmup_ms=0., budget=60, layer_calls=138)],
                    steps=8, replans=1, rollout_wall_s=1., video_sha256='fixture')
    tasks = ['a', 'b']
    baseline = [row(t, i, i == 0) for t in tasks for i in range(2)]
    improved = [row(t, i, True) for t in tasks for i in range(2)]
    rows = {m: baseline for m in COMPARISON_METHODS}
    rows['restore1_cg'] = improved
    result = build_result(rows, tasks, 2, 'self-test', {})
    assert result['complete'] and result['completed_new_rollouts'] == 8
    compare = result['comparisons'][0]
    assert compare['candidate_only_success'] == 2 and compare['comparator_only_success'] == 0
    assert compare['uncertainty']['macro_sr_delta'] == .5
    assert len(result['comparisons']) == 7 and '静态修复' in markdown(result)
    partial = dict(rows, exchange1_cg=[baseline[0]])
    result = build_result(partial, tasks, 2, 'partial-self-test', {})
    assert not result['complete'] and result['methods']['exchange1_cg']['macro_sr'] is None
    compare = next(c for c in result['comparisons'] if c['candidate'] == 'exchange1_cg')
    assert compare['paired_episodes'] == 1 and compare['missing_tasks'] == ['b']
    assert compare['incomplete_tasks'] == tasks
    weighted = hierarchical_bootstrap([np.ones(3), -np.ones(1)], repeats=1000)
    assert weighted['macro_sr_delta'] == 0 and weighted['observed_episode_weighted_delta'] == .5
    empty = method_summary([], tasks, 2)
    assert empty['macro_sr'] is None and empty['planning_wall_ms']['mean'] is None
    wrong = dict(rows, restore1_cg=[dict(improved[0], pair_sha256='wrong'), *improved[1:]])
    try:
        paired_comparison('restore1_cg', 'full_cg', wrong, tasks, 2)
    except AssertionError:
        pass
    else:
        raise AssertionError('Unpaired scenes accepted')
    print('ANALYSIS_SELF_TEST_PASSED', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shard', type=int)
    parser.add_argument('--final', action='store_true')
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    assert not (args.final and args.shard is not None), 'Choose --final or --shard'
    import run_common as common
    common.verify()
    protocol = common.read(ROOT / 'PROTOCOL.json')
    assert tuple(common.METHODS) == METHODS
    assert set(common.COMPARISON_METHODS) == set(COMPARISON_METHODS)
    tasks, n = protocol['tasks'], protocol['episodes_per_task_method']
    if args.shard is not None:
        key = str(args.shard)
        selected_tasks = protocol['shard_tasks'][key]
        selected_methods = protocol.get('shard_methods', {}).get(key, list(METHODS))
        if isinstance(selected_methods, str):
            selected_methods = [selected_methods]
        result, rows, sources = analyze_scope(common, selected_tasks, n, f'shard{args.shard}')
        needed = [m for m in selected_methods if not result['methods'][m]['complete']]
        status = dict(scope=result['scope'], complete=not needed, incomplete_new_methods=needed,
                      completed={m: result['methods'][m]['episodes'] for m in COMPARISON_METHODS},
                      comparison_complete=result['complete'])
        common.write(ROOT / 'jobs' / key / 'ANALYSIS_STATUS.json', status)
        if needed and not args.allow_partial:
            raise RuntimeError(f'Shard {args.shard} has incomplete new methods: {needed}')
        publish(common, ROOT / 'jobs' / key / 'analysis', result, rows, sources)
        if not args.allow_partial:
            # Avoid hashing every historical video after each unfinished shard.
            # Existence counts are explicitly not promoted to verified results.
            missing_new = [dict(task=task, method=method, episode_id=index)
                           for method in METHODS for task in tasks for index in range(n)
                           if not common.episode_path(task, method, index).exists()]
            if missing_new:
                common.write(ROOT / 'results' / f'STATUS_shard{key}.json', dict(
                    complete=False, shard_new_methods_verified=True,
                    expected_new_rollouts=len(tasks) * n * len(METHODS),
                    new_record_files_present=len(tasks) * n * len(METHODS) - len(missing_new),
                    missing_new_records=missing_new,
                    note='Other shards counted by file existence only; final analysis validates every record'))
                print('SHARD_COMPLETE_OTHER_SHARDS_PENDING', args.shard, len(missing_new), flush=True)
                return
    result, rows, sources = analyze_scope(common, tasks, n, 'all_tasks')
    status = dict(complete=result['complete'], new_rollouts_complete=result['new_rollouts_complete'],
                  completed_new_rollouts=result['completed_new_rollouts'],
                  expected_new_rollouts=result['expected_new_rollouts'],
                  completed={m: result['methods'][m]['episodes'] for m in COMPARISON_METHODS},
                  missing_records=result['missing_records'])
    common.write(ROOT / 'results' / 'STATUS.json', status)
    if result['complete']:
        publish(common, ROOT / 'results', result, rows, sources)
        print('ALL_COMPLETE', json.dumps({k: v for k, v in status.items() if k != 'missing_records'},
                                        ensure_ascii=False), flush=True)
    elif args.allow_partial:
        publish(common, ROOT / 'results' / 'partial', result, rows, sources)
        print('PARTIAL', json.dumps({k: v for k, v in status.items() if k != 'missing_records'},
                                   ensure_ascii=False), flush=True)
    elif args.final or args.shard is None:
        raise RuntimeError('Formal comparison incomplete; see results/STATUS.json; no missing episodes imputed')
    else:
        print('SHARD_COMPLETE_COMPARISON_PENDING', args.shard,
              result['completed_new_rollouts'], result['expected_new_rollouts'], flush=True)


if __name__ == '__main__':
    main()
