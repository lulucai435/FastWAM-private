"""Report the two fixed candidates against validated historical paired controls."""
import argparse
import csv
import importlib.util
import io
import os
from run_common import ROOT, HISTORICAL, METHODS, COMPARISON_METHODS, read, write, sha, load_episode, episode_path

spec = importlib.util.spec_from_file_location('_corrected_sr_statistics', HISTORICAL / 'analyze.py')
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


def main(final=False):
    protocol = read(ROOT / 'PROTOCOL.json')
    tasks, n = protocol['tasks'], protocol['episodes_per_task_method']
    rows = {m: [] for m in COMPARISON_METHODS}
    missing, pins = [], {}
    for method in COMPARISON_METHODS:
        for task in tasks:
            for index in range(n):
                row = load_episode(task, method, index)
                if row is None:
                    missing.append(dict(method=method, task=task, episode_id=index))
                    continue
                assert (row['task'], row['method'], row['episode_id']) == (task, method, index)
                rows[method].append(row)
                path = episode_path(task, method, index)
                pins[str(path)] = sha(path)
    assert not final or not missing, f'Final result has {len(missing)} missing records'
    summaries = {m: stats.method_summary(rows[m], tasks, n) for m in COMPARISON_METHODS}
    comparisons = [stats.paired_comparison(m, c, rows, tasks, n)
                   for m in METHODS for c in ('exchange1_cg', 'global50_cg')]
    result = dict(complete=not missing, formal_result=final and not missing,
        manifest_sha256=sha(ROOT / 'MANIFEST.json'), tasks=tasks, episodes_per_task_method=n,
        completed_new_rollouts=sum(len(rows[m]) for m in METHODS), expected_new_rollouts=240,
        completed_control_records=sum(len(rows[m]) for m in ('exchange1_cg', 'global50_cg')),
        expected_control_records=240, methods=summaries, comparisons=comparisons, missing=missing,
        closed_loop_sr=True, dynamic_budget=False, exploratory_seen_tasks_and_scenes=True,
        timing_limitations=stats.TIMING_LIMITATION, limitations=protocol['limitations'])
    out = ROOT / 'results' if final else ROOT / 'results/partial'
    out.mkdir(parents=True, exist_ok=True)
    write(out / 'RESULTS.json', result)
    write(out / 'PROVENANCE.json', dict(files=pins, manifest_sha256=result['manifest_sha256'],
        historical_artifacts='Each loaded historical record, runtime and video verified by original loader; records also pinned by baseline reuse audit.'))
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(['task', 'method', 'episode_id', 'scene_seed', 'success', 'layer_calls',
                     'steps', 'replans', 'rollout_wall_s', 'mean_plan_ms', 'pair_sha256'])
    for method in COMPARISON_METHODS:
        for r in rows[method]:
            writer.writerow([r['task'], method, r['episode_id'], r['scene_seed'], int(r['success']),
                r['plans'][0]['layer_calls'], r['steps'], r['replans'], r['rollout_wall_s'],
                sum(p['wall_ms'] for p in r['plans']) / len(r['plans']), r['pair_sha256']])
    atomic_text(out / 'EPISODES.csv', stream.getvalue())
    lines = ['# 修正低预算：配对闭环 SR', '',
        '**状态：' + ('完整探索性结果。' if final else '部分进度，尚非最终结果。') + '**', '',
        f"新 rollout 完成 {result['completed_new_rollouts']}/240；历史对照核验 {result['completed_control_records']}/240。", '',
        '固定 weighted124 与 terminal97 两个调度；每方案12任务×10个 canonical 场景。'
        '每次 plan 的预算在本轮固定，用于确定后续动态预算的可用档位。', '',
        '| 方法 | 完成 | 成功数 | 完整范围宏SR | 已完成样本SR | 平均规划ms |',
        '|---|---:|---:|---:|---:|---:|']
    def fmt(v, scale=1):
        return '—' if v is None else f'{v*scale:.2f}'
    for m, s in summaries.items():
        lines.append(f"| {m} | {s['episodes']}/120 | {s['successes']} | {fmt(s['macro_sr'],100)}% | {fmt(s['observed_pooled_sr'],100)}% | {fmt(s['planning_wall_ms']['mean'])} |")
    lines += ['', '| 候选 | 对照 | 配对数 | SR差/百分点 | 95%区间/百分点 | 仅候选成功 | 仅对照成功 |',
              '|---|---|---:|---:|---|---:|---:|']
    for c in comparisons:
        u = c['uncertainty']
        delta = fmt(u['macro_sr_delta'],100) if u else '—'
        interval = '[' + ', '.join(fmt(v,100) for v in u['ci95']) + ']' if u else '—'
        lines.append(f"| {c['candidate']} | {c['comparator']} | {c['paired_episodes']}/120 | {delta} | {interval} | {c['candidate_only_success']} | {c['comparator_only_success']} |")
    lines += ['', '| 任务 | ' + ' | '.join(COMPARISON_METHODS) + ' |',
              '|---|' + '---:|' * len(COMPARISON_METHODS)]
    for task in tasks:
        entries = [next(s for s in summaries[m]['per_task'] if s['task']==task) for m in COMPARISON_METHODS]
        lines.append('| ' + task + ' | ' + ' | '.join(f"{s['successes']}/{s['episodes']}" for s in entries) + ' |')
    lines += ['', '缺失 episode 不计失败、不替换场景。配对差按任务、再按任务内 episode 重采样10000次；'
        '部分结果仅描述共同完成子集，区间未作多重比较校正。', '',
        '任务和初始场景此前已使用；这是探索性静态预算实验，不是动态控制器或新任务泛化结果。'
        '有限样本差异不显著不能证明无损。历史对照来自其他 GPU 分配，时延只作描述，不能据此计算同机加速比。', '',
        '[逐 episode 表](EPISODES.csv) · [完整数据](RESULTS.json) · [来源记录](PROVENANCE.json)', '']
    atomic_text(out / 'REPORT_ZH.md', '\n'.join(lines))
    if final:
        write(out / 'COMPLETE.json', dict(manifest_sha256=result['manifest_sha256'],
            files={str(out/name):sha(out/name) for name in ('RESULTS.json','PROVENANCE.json','EPISODES.csv','REPORT_ZH.md')}))
    print('ANALYSIS_COMPLETE', str(out), result['completed_new_rollouts'], flush=True)


def atomic_text(path, content):
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(content)
    temp.replace(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--final', action='store_true')
    main(parser.parse_args().final)
