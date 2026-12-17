"""Rollout SR and measured total costs; local mismatch is not the endpoint."""
import argparse
import csv
import io
import numpy as np
from common import ROOT, METHODS, read, write, sha, protocol, load_episode, episode_path, scene_id


def stats(values):
    return dict(mean=float(np.mean(values)), median=float(np.median(values)), p95=float(np.quantile(values, .95))) if values else None


def paired(candidate, other, rows):
    a = {(r['task'], r['episode_id']): r for r in rows[candidate]}
    b = {(r['task'], r['episode_id']): r for r in rows[other]}
    keys = sorted(a.keys() & b.keys()); rng = np.random.default_rng(20261111)
    diffs = {k: int(a[k]['success']) - int(b[k]['success']) for k in keys}
    tasks = sorted({k[0] for k in keys}); samples = []
    if tasks:
        for _ in range(3000):
            picked = []
            for task in rng.choice(tasks, len(tasks), replace=True):
                v = [diffs[k] for k in keys if k[0] == task]
                picked.append(float(np.mean(rng.choice(v, len(v), replace=True))))
            samples.append(float(np.mean(picked)))
    joint = [k for k in keys if a[k]['success'] and b[k]['success']]
    return dict(candidate=candidate, control=other, paired_scenes=len(keys),
        sr_difference_pp=100 * float(np.mean(list(diffs.values()))) if keys else None,
        exploratory_hierarchical_bootstrap95_pp=(100 * np.quantile(samples, [.025, .975])).tolist() if samples else None,
        both_success=len(joint),
        common_success_total_plan_ms_ratio=stats([sum(p['wall_ms'] for p in a[k]['plans']) / sum(p['wall_ms'] for p in b[k]['plans']) for k in joint]),
        common_success_steps_ratio=stats([a[k]['steps'] / b[k]['steps'] for k in joint]),
        sr_interval_limit='Only4 seen tasks and20 scenes; exploratory, not a noninferiority conclusion')


def main(final=False):
    p = protocol(); rows = {m: [] for m in METHODS}; missing = []; pins = {}
    for method in METHODS:
        for task in p['tasks']:
            for index in range(p['episodes_per_task_method']):
                r = load_episode(task, method, index)
                if r is None: missing.append(dict(task=task, method=method, scene=scene_id(index))); continue
                rows[method].append(r); path = episode_path(task, method, scene_id(index)); pins[str(path)] = sha(path)
    assert not final or not missing
    summary = {}
    for method, episodes in rows.items():
        plans = [x for r in episodes for x in r['plans']]
        summary[method] = dict(episodes=len(episodes), successes=sum(r['success'] for r in episodes),
            actual_mean_calls=float(np.mean([x['layer_calls'] for x in plans])) if plans else None,
            episode_mean_calls=stats([float(np.mean([x['layer_calls'] for x in r['plans']])) for r in episodes]),
            plan_wall_ms=stats([x['wall_ms'] for x in plans]),
            feature_wall_ms=stats([x['feature_wall_ms'] for x in plans]),
            selector_cpu_ms=stats([x['selector_cpu_ms'] for x in plans]),
            total_calls=sum(x['layer_calls'] for x in plans),
            budget_histogram={str(b): sum(x['budget'] == b for x in plans) for b in (97, 138, 165)},
            episodes_with_switches=sum(len({x['budget'] for x in r['plans']}) > 1 for r in episodes),
            total_switches=sum(sum(a['budget'] != b['budget'] for a, b in zip(r['plans'], r['plans'][1:])) for r in episodes),
            total_planning_ms_per_episode=stats([sum(x['wall_ms'] for x in r['plans']) for r in episodes]),
            successful_episode_planning_ms=stats([sum(x['wall_ms'] for x in r['plans']) for r in episodes if r['success']]),
            rollout_wall_excluding_warmup_s=stats([r['rollout_wall_s'] - sum(x['warmup_ms'] for x in r['plans']) / 1000 for r in episodes]),
            per_task={t: dict(completed=sum(r['task'] == t for r in episodes), successes=sum(r['task'] == t and r['success'] for r in episodes)) for t in p['tasks']})
    comparisons = []
    for method in METHODS[1:]:
        c = paired('revision', method, rows)
        a, b = summary['revision']['actual_mean_calls'], summary[method]['actual_mean_calls']
        c['actual_mean_calls_delta'] = a - b if a is not None and b is not None else None
        c['approximately_matched_calls_within1'] = abs(a - b) <= 1 if a is not None and b is not None else False
        comparisons.append(c)
    out = ROOT / 'results' if final else ROOT / 'results/partial'; out.mkdir(parents=True, exist_ok=True)
    result = dict(complete=not missing, exploratory_pilot=True, completed=sum(map(len, rows.values())),
        expected=120, methods=summary, comparisons=comparisons, missing=missing,
        manifest_sha256=sha(ROOT / 'MANIFEST.json'), limitations=p['limitations'],
        timing_scope='infer_action through CPU return including readout and selected-action history; excludes preprocessing, warmup and simulator. Rollout wall separately subtracts warmup.')
    write(out / 'RESULTS.json', result); write(out / 'PROVENANCE.json', dict(files=pins))
    stream = io.StringIO(newline=''); writer = csv.writer(stream)
    writer.writerow(['task', 'method', 'scene', 'success', 'steps', 'plans', 'mean_calls', 'total_calls', 'total_plan_ms', 'budget_sequence'])
    for m, episodes in rows.items():
        for r in episodes:
            calls = [x['layer_calls'] for x in r['plans']]
            writer.writerow([r['task'], m, r['episode_id'], int(r['success']), r['steps'], len(calls), np.mean(calls), sum(calls), sum(x['wall_ms'] for x in r['plans']), ','.join(map(str, calls))])
    (out / 'EPISODES.csv').write_text(stream.getvalue())
    lines = ['# 改进ACS之上的逐inference动态预算', '', f"完成{result['completed']}/120。每个plan只执行33次公共前缀与一个所选后缀；修正量读取上一份实际所选计划。", '',
        '| 方法 | 成功/完成 | 实际平均层调用 | 平均plan毫秒 | 预算切换轨迹数 |', '|---|---:|---:|---:|---:|']
    def f(x): return '—' if x is None else f'{x:.3f}'
    for m, s in summary.items():
        lines.append(f"| {m} | {s['successes']}/{s['episodes']} | {f(s['actual_mean_calls'])} | {f(s['plan_wall_ms']['mean'] if s['plan_wall_ms'] else None)} | {s['episodes_with_switches']} |")
    lines += ['', '训练目标为平均138调用，实际闭环成本可能漂移；不同实际成本不能直接宣称等预算优势。动态切换本身也不构成收益。',
        '完整rollout的总规划耗时、各档占比、P95、逐场景预算序列、配对SR差与区间、共同成功场景的总规划时间比见RESULTS.json和EPISODES.csv。失败的超时长度不能当作成功完成速度。',
        '本轮4个已见任务、20个新策略评测场景是开发pilot；不能用几例差异宣称无损或泛化。']
    (out / 'REPORT_ZH.md').write_text('\n'.join(lines) + '\n')
    if final: write(out / 'COMPLETE.json', dict(files={str(out / n): sha(out / n) for n in ('RESULTS.json', 'REPORT_ZH.md', 'EPISODES.csv', 'PROVENANCE.json')}))
    print('REVISION_PILOT_PROGRESS', result['completed'], '/120', str(out), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--final', action='store_true')
    main(parser.parse_args().final)
