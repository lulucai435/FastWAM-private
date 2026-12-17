"""Hash-verified, paired offline screening; no SR or deployment-speed claims."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
from pathlib import Path

import numpy as np

import collect
from experiment_io import ROOT, read, sha, write

BOOTSTRAP_REPEATS = 5000
BOOTSTRAP_SEED = 20261101
METRICS = ('rmse8', 'rmse32', 'max_abs8', 'max_abs32')
REQUIRED_GATES = ('Captured Full equals native eager Full exactly',
                  'FP32-delta all-fresh loop equals native Full exactly',
                  'BF16 G50 replay exact after candidate and precision sweep')
LIMITATIONS = [
    'Offline 24-state screening on12 seen tasks, with2 distinct new episodes per task; not a closed-loop SR experiment.',
    'Bootstrap intervals resample tasks, then paired episodes; they are exploratory and unadjusted for multiple comparisons.',
    'P90/P95 and maximum over24 states are descriptive; this sample does not establish stable tail behavior.',
    'Actual layer calls are counted; diagnostic collection wall time is not deployment latency or a measured speedup.',
    'FP32-delta and BF16 controls have the same mask/calls but may differ in bandwidth, storage and conversion overhead.',
    'Numerically certified similarity-objective optima do not establish optimal action quality or SR.',
]


def identity_for(root):
    return dict(manifest_sha256=sha(root / 'MANIFEST.json'),
        cohort_sha256=sha(root / 'COHORT.json'), schedules_sha256=sha(root / 'SCHEDULES.json'),
        baseline_schedules_sha256=sha(collect.BASELINE_FILE), collector_sha256=sha(root / 'collect.py'),
        runtime_controls_sha256=sha(root / 'runtime_controls.py'),
        prior_collector_sha256=sha(collect.PRIOR_COLLECTOR))


def validate_state(folder, row, arms, identity, baseline_spec):
    """Read only committed states; malformed committed states are hard failures."""
    folder = Path(folder)
    receipt = collect.checked(folder, identity, row)
    if not receipt:
        return None
    assert sha(row['file']) == row['observation_sha256'], row['file']
    state = read(folder / 'STATE.json')
    selected = collect.select_arms(arms, row)
    names = [arm['name'] for arm in selected]
    dtypes = [arm['cache_dtype'] for arm in selected]
    expected_calls = np.asarray([arm['calls'] for arm in selected], dtype=np.int64)
    expected_step_calls = np.asarray([(~np.asarray(arm['mask'], dtype=bool)).sum(1) for arm in selected])
    assert state['arm_names'] == names and state['cache_dtypes'] == dtypes
    assert state['actual_calls'] == expected_calls.tolist()
    assert state['per_step_calls'] == expected_step_calls.tolist()
    assert all(gate in state['gates'] for gate in REQUIRED_GATES)
    assert np.isfinite(state['elapsed_diagnostic_seconds']) and state['elapsed_diagnostic_seconds'] >= 0
    runtime_dir = Path(state['runtime_path'])
    assert {str(runtime_dir / name) for name in ('RUNTIME.json', 'CONFIG.yaml')} == set(state['runtime_files'])
    runtime = read(runtime_dir / 'RUNTIME.json')
    for key, expected in identity.items():
        assert runtime[key] == expected, (runtime_dir, key)
    assert runtime['diagnostic_only'] is True
    assert runtime['deployment_latency_measured'] is False and runtime['sr_measured'] is False
    required = {'arm_names', 'cache_dtypes', 'actions', 'reference', 'calls', 'per_step_calls',
                *METRICS, 'baseline_names', 'baseline_actions', 'baseline_calls'}
    with np.load(folder / 'arrays.npz', allow_pickle=False) as data:
        assert set(data.files) == required
        arrays = {key: data[key].copy() for key in data.files}
    assert arrays['arm_names'].tolist() == names and arrays['cache_dtypes'].tolist() == dtypes
    assert arrays['actions'].shape == (len(selected), 32, 14)
    assert arrays['reference'].shape == (32, 14)
    assert arrays['baseline_actions'].shape == (3, 32, 14)
    for key in ('actions', 'reference', 'baseline_actions'):
        assert arrays[key].dtype == np.float32 and np.isfinite(arrays[key]).all(), key
    assert arrays['calls'].dtype.kind in 'iu' and arrays['per_step_calls'].dtype.kind in 'iu'
    np.testing.assert_array_equal(arrays['calls'], expected_calls)
    np.testing.assert_array_equal(arrays['per_step_calls'], expected_step_calls)
    assert arrays['baseline_names'].tolist() == list(collect.BASELINE_NAMES)
    np.testing.assert_array_equal(arrays['baseline_calls'], [300, 165, 138])
    np.testing.assert_array_equal(arrays['baseline_actions'][0], arrays['reference'])
    baseline_masks = [baseline_spec['masks'][baseline_spec['budgets'].index(b)] for b in (0, 50, 60)]
    for index, arm in enumerate(selected):
        mask = collect.validate_mask(arm['mask'])
        assert int((~mask).sum()) == arm['calls']
        if arm.get('mask_sha256') is not None:
            assert hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest() == arm['mask_sha256']
        if arm['cache_dtype'] == 'bfloat16':
            for baseline_index, baseline_mask in enumerate(baseline_masks):
                if arm['mask'] == baseline_mask:
                    np.testing.assert_array_equal(arrays['actions'][index], arrays['baseline_actions'][baseline_index])
    recomputed = collect.error_metrics(arrays['actions'], arrays['reference'])
    for key, value in recomputed.items():
        assert arrays[key].shape == (len(selected),) and np.isfinite(arrays[key]).all()
        np.testing.assert_allclose(arrays[key], value, rtol=1e-12, atol=1e-14,
                                   err_msg=f'{folder}: incorrect stored {key}')
    if row.get('archive_dir'):
        archived, archive_sha = collect.prior.archive_actions(row, baseline_spec)
        assert state['archive_receipt_sha256'] == archive_sha
        np.testing.assert_array_equal(arrays['baseline_actions'], archived)
        comparison = collect.prior.compare_archive(arrays['baseline_actions'], archived)
        assert state['archive_comparison'] == comparison and all(v['exact'] for v in comparison.values())
        assert 'Fresh Full/G50/G60 equal historical same-input actions exactly' in state['gates']
    else:
        assert state['archive_comparison'] is None and state['archive_receipt_sha256'] is None
    sources = {str(folder / 'COMPLETE.json'): sha(folder / 'COMPLETE.json'),
               str(Path(row['file'])): row['observation_sha256'], **state['runtime_files']}
    return dict(row=row, metrics={name: {key: float(value[i]) for key, value in recomputed.items()}
                                  for i, name in enumerate(names)},
                gates=list(state['gates']), archive_comparison=state['archive_comparison'],
                actual_calls=expected_calls.tolist(), source_files=sources,
                elapsed_diagnostic_seconds=float(state['elapsed_diagnostic_seconds']))


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    assert values.ndim == 1 and np.isfinite(values).all()
    if not len(values):
        return dict(count=0, mean=None, median=None, p90=None, p95=None, maximum=None)
    return dict(count=len(values), mean=float(values.mean()), median=float(np.median(values)),
                p90=float(np.quantile(values, .9)), p95=float(np.quantile(values, .95)),
                maximum=float(values.max()))


def comparison_specs(arms):
    names = {arm['name'] for arm in arms}
    specs = []
    for calls, legacy in ((138, 'global60'), (124, 'global65')):
        fixed, fixed_w = f'qfixed_plain_b{calls}', f'qfixed_weighted_b{calls}'
        free, free_w = f'qfree_plain_b{calls}', f'qfree_weighted_b{calls}'
        specs.extend([(fixed, legacy, 'joint_coverage_vs_greedy_repair'),
                      (free, fixed, 'free_quota_at_plain_objective'),
                      (fixed_w, fixed, 'integration_weight_at_fixed_quota'),
                      (free_w, free, 'integration_weight_at_free_quota'),
                      (free_w, fixed_w, 'free_quota_at_weighted_objective')])
        if calls == 138:
            specs.extend((name, 'exchange1', 'strong_equal_call_baseline')
                         for name in (fixed, fixed_w, free, free_w, 'terminal_plain_b138'))
    specs.extend((arm['name'], arm['parent_arm'], 'same_mask_precision_control')
                 for arm in arms if arm['family'] == 'precision_control')
    return [dict(candidate=a, reference=b, mechanism=why) for a, b, why in specs if a in names and b in names]


def paired_bootstrap(states, candidate, reference, metric, repeats=BOOTSTRAP_REPEATS):
    """Task-cluster bootstrap, then paired distinct episodes within each draw."""
    groups = {}
    for state in states:
        assert state['row'].get('evaluation_role', 'screen') == 'screen'
        if candidate not in state['metrics'] or reference not in state['metrics']:
            continue
        row = state['row']
        group = groups.setdefault(int(row['task_index']), {})
        assert int(row['episode_index']) not in group, 'Exactly one screening observation per episode is expected'
        group[int(row['episode_index'])] = (state['metrics'][candidate][metric], state['metrics'][reference][metric])
    if not groups:
        return dict(paired_states=0, tasks=0, macro_mean_difference=None, ratio_of_macro_means=None,
                    ci95=None, per_task=[])
    task_ids = sorted(groups)
    pairs = [np.asarray([groups[t][e] for e in sorted(groups[t])], dtype=float) for t in task_ids]
    candidate_mean = float(np.mean([p[:, 0].mean() for p in pairs]))
    reference_mean = float(np.mean([p[:, 1].mean() for p in pairs]))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    task_draws = rng.integers(len(pairs), size=(repeats, len(pairs)))
    bootstrap = np.empty_like(task_draws, dtype=float)
    for index, pair in enumerate(pairs):
        positions = np.where(task_draws == index)
        episode_indices = rng.integers(len(pair), size=(len(positions[0]), len(pair)))
        deltas = pair[:, 0] - pair[:, 1]
        bootstrap[positions] = deltas[episode_indices].mean(1)
    distribution = bootstrap.mean(1)
    per_task = [dict(task_index=t, paired_states=len(p), episode_indices=sorted(groups[t]),
                     candidate_mean=float(p[:, 0].mean()), reference_mean=float(p[:, 1].mean()),
                     mean_difference=float((p[:, 0] - p[:, 1]).mean())) for t, p in zip(task_ids, pairs)]
    all_pairs = np.concatenate(pairs)
    return dict(paired_states=len(all_pairs), tasks=len(pairs),
        candidate_macro_mean=candidate_mean, reference_macro_mean=reference_mean,
        macro_mean_difference=candidate_mean - reference_mean,
        observed_state_mean_difference=float((all_pairs[:, 0] - all_pairs[:, 1]).mean()),
        ratio_of_macro_means=None if reference_mean == 0 else candidate_mean / reference_mean,
        ratio_undefined_reason='Zero reference mean' if reference_mean == 0 else None,
        ci95=np.quantile(distribution, [.025, .975]).tolist(),
        improved_states=int((all_pairs[:, 0] < all_pairs[:, 1]).sum()),
        worsened_states=int((all_pairs[:, 0] > all_pairs[:, 1]).sum()),
        equal_states=int((all_pairs[:, 0] == all_pairs[:, 1]).sum()),
        per_task=per_task, repeats=repeats, seed=BOOTSTRAP_SEED,
        sign='Candidate minus reference; negative means lower error',
        resampling='Tasks with replacement, then distinct paired episodes with replacement inside each sampled task',
        interpretation='Exploratory small-sample interval, no multiplicity correction or formal confirmatory significance claim')


def build_results(cohort, arms, states, identity=None, repeats=BOOTSTRAP_REPEATS):
    expected_screen = [r for r in cohort if r.get('evaluation_role', 'screen') == 'screen']
    expected_gates = [r for r in cohort if r.get('evaluation_role', 'screen') == 'reproduction_gate']
    observed = {(s['row']['split'], int(s['row']['id'])) for s in states}
    missing = [dict(split=r['split'], id=int(r['id']), task_index=int(r['task_index']),
                    evaluation_role=r.get('evaluation_role', 'screen')) for r in cohort
               if (r['split'], int(r['id'])) not in observed]
    screen = [s for s in states if s['row'].get('evaluation_role', 'screen') == 'screen']
    gates = [s for s in states if s['row'].get('evaluation_role', 'screen') == 'reproduction_gate']
    arm_results = []
    arm_map = {arm['name']: arm for arm in arms}
    for arm in arms:
        selected = [s for s in screen if arm['name'] in s['metrics']]
        per_task = []
        for task in sorted({int(r['task_index']) for r in expected_screen}):
            rows = [s for s in selected if int(s['row']['task_index']) == task]
            per_task.append(dict(task_index=task, states=len(rows),
                expected_states=sum(int(r['task_index']) == task for r in expected_screen),
                metrics={m: summary([s['metrics'][arm['name']][m] for s in rows]) for m in METRICS}))
        arm_results.append(dict(name=arm['name'], family=arm['family'], calls=arm['calls'],
            cache_dtype=arm['cache_dtype'], mask_sha256=arm.get('mask_sha256'),
            complete=len(selected) == len(expected_screen), states=len(selected), expected_states=len(expected_screen),
            metrics={m: summary([s['metrics'][arm['name']][m] for s in selected]) for m in METRICS}, per_task=per_task))
    comparisons = []
    for spec in comparison_specs(arms):
        candidate, reference = arm_map[spec['candidate']], arm_map[spec['reference']]
        if spec['mechanism'] == 'same_mask_precision_control':
            assert candidate['mask'] == reference['mask']
            assert candidate['cache_dtype'] == 'float32_delta' and reference['cache_dtype'] == 'bfloat16'
        same_calls = candidate['calls'] == reference['calls']
        assert same_calls, 'Prespecified mechanism comparisons must have equal layer-call budgets'
        comparisons.append(dict(**spec, candidate_calls=candidate['calls'], reference_calls=reference['calls'],
            same_layer_call_budget=same_calls, same_cache_dtype=candidate['cache_dtype'] == reference['cache_dtype'],
            metrics={m: paired_bootstrap(screen, spec['candidate'], spec['reference'], m, repeats)
                     for m in ('rmse8', 'rmse32')}))
    return dict(complete=not missing, screen_complete=len(screen) == len(expected_screen),
        gates_complete=len(gates) == len(expected_gates), expected_states=len(cohort), verified_states=len(states),
        expected_screen_states=len(expected_screen), verified_screen_states=len(screen),
        expected_reproduction_gates=len(expected_gates), verified_reproduction_gates=len(gates),
        missing_states=missing, identity=identity or {}, arms=arm_results, comparisons=comparisons,
        reproduction_gates=[dict(input=s['row'], passed=True, gate_checks=s['gates'],
                                 archive_comparison=s['archive_comparison'], actual_calls=s['actual_calls']) for s in gates],
        limitations=LIMITATIONS,
        metric_definition='Each state produces one RMSE over first8x14 or all32x14 action elements against native eager Full; summaries are distributions of those state RMSEs.',
        statistical_scope='12 task clusters and2 distinct episodes per task when complete; partial summaries condition only on observed states.',
        sr_measured=False, deployment_latency_measured=False)


def _number(value):
    return '—' if value is None else f'{value:.7f}'


def render_report(result):
    lines = ['# ACS 层间预算分配：离线动作误差筛查', '',
        f"状态：{'完整' if result['complete'] else '未完成，仅报告已核验样本'}。screen {result['verified_screen_states']}/{result['expected_screen_states']}；复现门禁 {result['verified_reproduction_gates']}/{result['expected_reproduction_gates']}。", '',
        '本报告仅分析新 screen 状态；两个历史复现门禁不进入均值、百分位或 bootstrap。所有候选在看到新动作输出前已固定。', '',
        '每个状态先计算前8×14和全32×14动作相对 native eager Full 的 RMSE，再跨状态汇总。P90/P95/max 只是本小样本的描述，不能宣称尾部稳定。', '',
        '## 门禁与完整性', '',
        '已完成记录均通过输入、源码身份、运行配置、数组与状态收据哈希校验；实际总层调用和逐步调用必须与固定 mask 一致；所有误差从保存的动作重新计算。', '',
        '| 复现门禁状态 | split / id | 历史 Full/G50/G60 精确一致 |',
        '|---|---|---|']
    for gate in result['reproduction_gates']:
        row = gate['input']
        exact = gate['archive_comparison'] is not None and all(v['exact'] for v in gate['archive_comparison'].values())
        lines.append(f"| 已通过 | {row['split']} / {row['id']} | {exact} |")
    if result['missing_states']:
        lines.extend(['', f"尚缺 {len(result['missing_states'])} 个状态；缺失清单见 RESULTS.json，未填补或视作失败。"])
    for metric, title in (('rmse8', '前8动作 RMSE'), ('rmse32', '全32动作 RMSE')):
        lines.extend(['', f'## {title}', '',
            '| Arm | 实际层调用 | 缓存精度 | 状态数 | 均值 | 中位 | P90 | P95 | 最大 |',
            '|---|---:|---|---:|---:|---:|---:|---:|---:|'])
        for arm in result['arms']:
            stat = arm['metrics'][metric]
            values = ' | '.join(_number(stat[k]) for k in ('mean', 'median', 'p90', 'p95', 'maximum'))
            lines.append(f"| {arm['name']} | {arm['calls']} | {arm['cache_dtype']} | {arm['states']}/{arm['expected_states']} | {values} |")
    lines.extend(['', '## 预声明的同层调用量比较', '',
        '差值为 candidate − reference，负值表示候选误差更低；比率为候选/对照的任务均值。按任务、再按任务内配对 episode 重采样；区间是小样本探索结果，未做多重比较校正。', '',
        '124次与138次候选分别比较；不将不同调用量称为同预算。FP32对照虽同mask/层调用，仍有额外存储、带宽和转换成本。'])
    for metric, title in (('rmse8', '前8'), ('rmse32', '全32')):
        lines.extend(['', f'### {title} RMSE 配对差', '',
            '| 候选 | 对照 | 调用数 | 配对状态 | 任务均值差 | 候选/对照 | 探索95%区间 |',
            '|---|---|---:|---:|---:|---:|---|'])
        for item in result['comparisons']:
            stat = item['metrics'][metric]
            ci = '—' if stat['ci95'] is None else '[' + ', '.join(_number(v) for v in stat['ci95']) + ']'
            lines.append(f"| {item['candidate']} | {item['reference']} | {item['candidate_calls']} | {stat['paired_states']} | {_number(stat['macro_mean_difference'])} | {_number(stat['ratio_of_macro_means'])} | {ci} |")
    lines.extend(['', '## 解释范围', '',
        '- 本轮没有闭环成功率结果，也没有部署后端时延或加速比测量。',
        '- 相似度目标的数值最优证书，不等于动作误差或成功率最优。',
        '- 固定配额精确求解对旧ACS的差异用于识别非空步贪心修补；2×2对照分离层间配额和积分步长权重。',
        '- exchange1 是138次调用的强静态基线；只超过原Global60不足以建立额外方法收益。',
        '- 24状态只用于筛查明显机制及失败模式；后续需更大独立样本、闭环评测和真实时延验证。', '',
        '[完整数值与来源](RESULTS.json) · [逐状态记录](per_state.csv)', ''])
    return '\n'.join(lines)


def publish(out, result, states, arms):
    out.mkdir(parents=True, exist_ok=True)
    write(out / 'RESULTS.json', result)
    (out / 'REPORT_ZH.md').write_text(render_report(result))
    by_name = {arm['name']: arm for arm in arms}
    fields = ['split', 'state_id', 'task_index', 'episode_index', 'frame_index', 'arm', 'cache_dtype', 'calls', *METRICS]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fields)
    writer.writeheader()
    for state in states:
        row = state['row']
        if row.get('evaluation_role', 'screen') != 'screen':
            continue
        for name, metrics in state['metrics'].items():
            arm = by_name[name]
            writer.writerow(dict(split=row['split'], state_id=row['id'], task_index=row['task_index'],
                episode_index=row['episode_index'], frame_index=row['frame_index'], arm=name,
                cache_dtype=arm['cache_dtype'], calls=arm['calls'], **metrics))
    (out / 'per_state.csv').write_text(buffer.getvalue())
    write(out / 'COMPLETE.json', dict(analysis_complete=True, collection_complete=result['complete'],
        manifest_sha256=result['identity']['manifest_sha256'],
        files={name: sha(out / name) for name in ('RESULTS.json', 'REPORT_ZH.md', 'per_state.csv')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    collect.verify_manifest(ROOT / 'MANIFEST.json')
    identity = identity_for(ROOT)
    rows = collect.load_rows(ROOT / 'COHORT.json')
    arms = collect.load_arms(ROOT / 'SCHEDULES.json')
    assert len(arms) == 23 and len(rows) == 26
    screen_rows = [r for r in rows if r.get('evaluation_role', 'screen') == 'screen']
    assert len(screen_rows) == 24
    assert Counter(int(r['task_index']) for r in screen_rows) == dict.fromkeys(range(12), 2)
    assert len({(r['task_index'], r['episode_index']) for r in screen_rows}) == 24
    assert all(collect.select_arms(arms, row) == arms for row in screen_rows)
    assert sum(row.get('evaluation_role') == 'reproduction_gate' for row in rows) == 2
    baseline = read(collect.BASELINE_FILE)
    states, source_files = [], {str(ROOT / 'MANIFEST.json'): identity['manifest_sha256'],
        str(ROOT / 'COHORT.json'): identity['cohort_sha256'], str(ROOT / 'SCHEDULES.json'): identity['schedules_sha256'],
        str(Path(__file__).resolve()): sha(__file__)}
    for row in rows:
        state = validate_state(ROOT / 'collected' / row['split'] / f'{int(row["id"]):05d}', row, arms, identity, baseline)
        if state is None:
            continue
        states.append(state)
        for filename, digest in state['source_files'].items():
            assert filename not in source_files or source_files[filename] == digest
            source_files[filename] = digest
    result = build_results(rows, arms, states, identity)
    assert len(result['comparisons']) == 22
    result['source_files'] = source_files
    write(ROOT / 'results/STATUS.json', {key: result[key] for key in (
        'complete', 'expected_states', 'verified_states', 'expected_screen_states', 'verified_screen_states',
        'expected_reproduction_gates', 'verified_reproduction_gates', 'missing_states')})
    if not result['complete'] and not args.allow_partial:
        raise RuntimeError(f'Collection incomplete: {result["verified_states"]}/26 states; use --allow-partial for an explicitly partial report')
    out = ROOT / 'results' if result['complete'] else ROOT / 'results/partial'
    publish(out, result, states, arms)
    print('ANALYSIS_COMPLETE', result['complete'], result['verified_screen_states'], result['verified_reproduction_gates'], str(out), flush=True)


if __name__ == '__main__':
    main()
