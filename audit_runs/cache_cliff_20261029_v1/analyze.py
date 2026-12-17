"""Analyze every prespecified cache-cliff arm without selecting a test winner.

Only reads sealed inputs and completed GPU measurements. The output uncertainty
is a paired task-cluster bootstrap, not an independent-state confidence interval.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BOOTSTRAP_REPEATS = 10000
BOOTSTRAP_SEED = 20261029


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n')
    temporary.replace(path)


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    assert values.ndim == 1 and len(values) and np.isfinite(values).all()
    return dict(mean=float(values.mean()), median=float(np.median(values)),
                p90=float(np.quantile(values, .90)),
                p99=float(np.quantile(values, .99)),
                minimum=float(values.min()), maximum=float(values.max()))


def paired_cluster(delta, tasks, repeats=BOOTSTRAP_REPEATS):
    """Give each task equal weight; resample paired task means together."""
    delta, tasks = np.asarray(delta, float), np.asarray(tasks)
    unique = np.unique(tasks)
    task_means = np.array([delta[tasks == task].mean() for task in unique])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample = task_means[rng.integers(len(unique), size=(repeats, len(unique)))].mean(1)
    interval = np.quantile(sample, [.025, .975]).tolist()
    return dict(state_weighted_mean_difference=float(delta.mean()),
                task_weighted_mean_difference=float(task_means.mean()),
                task_cluster_bootstrap_95ci=interval, tasks=len(unique),
                repeats=repeats, seed=BOOTSTRAP_SEED,
                improved_states=int((delta < 0).sum()),
                unchanged_states=int((delta == 0).sum()),
                worsened_states=int((delta > 0).sum()),
                interpretation='Candidate minus comparator; negative means lower RMSE. '
                'Exploratory paired task bootstrap; no multiplicity correction.')


def load(root, cohort_path, schedules_path, collected, allow_partial):
    manifest_path = root / 'MANIFEST.json'
    assert manifest_path.exists(), 'Run preparation and sealing before analysis'
    manifest = read(manifest_path)
    for filename, digest in manifest['files'].items():
        path = Path(filename)
        if not path.is_absolute():
            path = root / path
        assert sha(path) == digest, f'Manifest mismatch: {path}'
    cohort = read(cohort_path)
    rows = cohort['rows'] if isinstance(cohort, dict) else cohort
    bank = read(schedules_path)
    arms = bank['arms']
    if isinstance(arms, dict):
        arms = [dict(value, name=name) for name, value in arms.items()]
    names = [arm['name'] for arm in arms]
    assert len(names) == len(set(names)) and 'global50' in names and 'global60' in names
    expected_calls = np.array([int(arm['calls']) for arm in arms])
    for arm, calls in zip(arms, expected_calls):
        mask = np.asarray(arm['mask'], bool)
        assert mask.shape == (10, 30) and (~mask).sum() == calls
    expected = dict(manifest_sha256=sha(manifest_path),
                    cohort_sha256=sha(cohort_path),
                    schedules_sha256=sha(schedules_path))
    loaded, errors, calls_by_state, missing, provenance = [], [], [], [], {}
    keys = [(row['split'], int(row['id'])) for row in rows]
    assert len(keys) == len(set(keys)), 'Duplicate split/state ID in cohort'
    for row in rows:
        folder = collected / row['split'] / f'{row["id"]:05d}'
        receipt_path = folder / 'COMPLETE.json'
        if not receipt_path.exists():
            missing.append(dict(split=row['split'], id=row['id'], folder=str(folder)))
            continue
        receipt = read(receipt_path)
        for key, value in expected.items():
            assert receipt[key] == value, (receipt_path, key)
        assert receipt['input_sha256'] == row['observation_sha256']
        assert receipt['collector_sha256'] == sha(root / 'collect.py')
        for filename, digest in receipt['files'].items():
            assert sha(folder / filename) == digest, (folder, filename)
        assert {'arrays.npz', 'STATE.json'} <= receipt['files'].keys()
        state = read(folder / 'STATE.json')
        assert state['input'] == row, (folder, 'input')
        assert state.get('runtime_files'), (folder, 'missing runtime provenance')
        for filename, digest in state['runtime_files'].items():
            assert sha(filename) == digest, (folder, filename)
        with np.load(folder / 'arrays.npz', allow_pickle=False) as array:
            assert array['arm_names'].tolist() == names, folder
            action = array['actions'].astype(np.float64)
            reference = array['reference'].astype(np.float64)
            calls = array['calls']
            assert action.shape == (len(arms), 32, 14)
            assert reference.shape == (32, 14)
            assert np.isfinite(action).all() and np.isfinite(reference).all()
            np.testing.assert_array_equal(calls, expected_calls)
            error = np.sqrt(np.mean((action[:, :8] - reference[None, :8]) ** 2,
                                    axis=(1, 2)))
            np.testing.assert_allclose(error, array['rmse8'], rtol=1e-7, atol=1e-12)
            assert array['baseline_names'].tolist() == ['full', 'global50', 'global60']
            baseline = array['baseline_actions'].astype(np.float64)
            assert baseline.shape == (3, 32, 14)
            np.testing.assert_array_equal(baseline[0], reference)
            np.testing.assert_array_equal(array['baseline_calls'], [300, 165, 138])
            for i, name in enumerate(['full', 'global50', 'global60']):
                if name in names:
                    np.testing.assert_array_equal(action[names.index(name)], baseline[i])
        loaded.append(row)
        errors.append(error)
        calls_by_state.append(calls)
        provenance[str(receipt_path)] = sha(receipt_path)
    if missing and not allow_partial:
        raise RuntimeError(f'{len(missing)}/{len(rows)} states incomplete; first: {missing[0]}')
    assert loaded, 'No completed states'
    return arms, loaded, np.stack(errors), np.stack(calls_by_state), missing, provenance, len(rows)


def describe(arms, rows, error, calls):
    names = [arm['name'] for arm in arms]
    index50, index60 = names.index('global50'), names.index('global60')
    tasks = np.asarray([row['task_index'] for row in rows])
    result = dict(states=len(rows), tasks=len(set(tasks.tolist())),
                  episodes=len({row['episode_index'] for row in rows}), arms={},
                  comparisons=[], adjacent_global_intervals=[], per_task={})
    base = error[:, index50]
    assert (base > 0).all(), 'G50 zero error prevents relative-error summary'
    for j, arm in enumerate(arms):
        result['arms'][arm['name']] = dict(
            family=arm.get('family', 'unspecified'),
            nominal_budget=arm.get('nominal_budget', arm.get('budget')),
            actual_calls=summary(calls[:, j]), rmse8=summary(error[:, j]),
            pooled_rmse8=float(np.sqrt(np.mean(error[:, j] ** 2))),
            ratio_to_own_global50=summary(error[:, j] / base),
            paired_vs_global50=paired_cluster(error[:, j] - base, tasks))
    for task in sorted(set(tasks.tolist())):
        selected = tasks == task
        result['per_task'][str(task)] = dict(
            states=int(selected.sum()),
            means={name: float(error[selected, j].mean()) for j, name in enumerate(names)},
            median_ratio_to_global50={name: float(np.median(error[selected, j] / base[selected]))
                                      for j, name in enumerate(names)})

    def comparison(j, k, reason):
        result['comparisons'].append(dict(
            candidate=names[j], comparator=names[k], reason=reason,
            candidate_calls=int(calls[0, j]), comparator_calls=int(calls[0, k]),
            exact_same_cost=bool(calls[0, j] == calls[0, k]),
            delta_calls=int(calls[0, j] - calls[0, k]),
            **paired_cluster(error[:, j] - error[:, k], tasks)))

    for j, arm in enumerate(arms):
        name = arm['name']
        if name in ('full', 'global50', 'global60'):
            continue
        # All nonstandard arms get every exact-cost standard/nested comparator.
        if not name.startswith('global'):
            for k, other in enumerate(arms):
                if j == k or calls[0, j] != calls[0, k]:
                    continue
                if other['name'].startswith('global') or other['name'].startswith('nested'):
                    comparison(j, k, 'exact_cost_reference')
        if any(token in name.lower() for token in ('restore', 'recover', 'repair', 'swap', 'exchange')):
            if not any(c['candidate'] == name and c['comparator'] == 'global60'
                       for c in result['comparisons']):
                comparison(j, index60, 'repair_vs_global60; extra calls explicitly reported')
            if calls[0, j] > calls[0, index60]:
                refs = [k for k, a in enumerate(arms)
                        if a['name'].startswith(('global', 'nested')) and a['name'] != 'full']
                distances = np.abs(calls[0, refs] - calls[0, j])
                # Prespecified nearest-cost comparators, with ties all retained.
                for k in np.asarray(refs)[distances == distances.min()]:
                    if not any(c['candidate'] == name and c['comparator'] == names[k]
                               for c in result['comparisons']):
                        comparison(j, int(k), 'nearest_cost_reference; unequal cost is not an efficiency gain')
    standard = [names.index(f'global{b}') for b in (50, 52, 54, 56, 58, 60)
                if f'global{b}' in names]
    for left, right in zip(standard[:-1], standard[1:]):
        delta = error[:, right] - error[:, left]
        removed = int(calls[0, left] - calls[0, right])
        result['adjacent_global_intervals'].append(dict(
            left=names[left], right=names[right], calls_removed=removed,
            mean_error_increment=float(delta.mean()),
            mean_error_increment_per_removed_call=float(delta.mean() / removed),
            ratio=summary(error[:, right] / error[:, left]),
            paired=paired_cluster(delta, tasks)))
    return result


def plot(path, arms, rows, error, calls, split):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/cache-cliff-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = [arm['name'] for arm in arms]
    ix50 = names.index('global50')
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)
    colors = {'global': '#1f77b4', 'nested': '#ff7f0e', 'swap': '#2ca02c',
              'restore': '#9467bd', 'other': '#7f7f7f'}
    for prefix in ('global', 'nested'):
        ids = [j for j, name in enumerate(names) if name.startswith(prefix)]
        ids.sort(key=lambda j: calls[0, j])
        if not ids:
            continue
        axes[0].plot(calls[0, ids], error[:, ids].mean(0), 'o-',
                     color=colors[prefix], label=prefix + ' mean')
        axes[0].plot(calls[0, ids], np.quantile(error[:, ids], .9, axis=0), '--',
                     color=colors[prefix], label=prefix + ' P90')
    other = [j for j, name in enumerate(names) if not name.startswith(('global', 'nested'))
             and name != 'full']
    for kind in ('swap', 'restore', 'other'):
        selected = [j for j in other if
                    ('swap' if any(t in names[j] for t in ('swap', 'exchange')) else
                     'restore' if any(t in names[j] for t in ('restore', 'recover', 'repair'))
                     else 'other') == kind]
        if selected:
            axes[0].scatter(calls[0, selected], error[:, selected].mean(0),
                            color=colors[kind], marker='x', label=kind)
    axes[0].set(xlabel='Actual action-layer calls', ylabel='RMSE (first 8 actions)',
                title='Measured cost-error curves')
    axes[0].legend(fontsize=8)
    standard = [(b, names.index(f'global{b}')) for b in (50, 52, 54, 56, 58, 60)
                if f'global{b}' in names]
    x, ids = zip(*standard)
    ratio = error[:, ids] / error[:, ix50, None]
    for values in ratio:
        axes[1].plot(x, values, color='#1f77b4', alpha=.13, lw=.6)
    axes[1].plot(x, np.median(ratio, axis=0), 'ko-', label='Median state ratio')
    axes[1].axhline(1, color='grey', ls=':')
    axes[1].set(xlabel='Nominal ACS skip budget (%)', ylabel='RMSE / same-state Global50',
                yscale='log', title='State-wise cliff location', xticks=list(x))
    axes[1].legend(fontsize=8)
    if other:
        ypos = np.arange(len(other))
        axes[2].barh(ypos, error[:, other].mean(0), color='#9467bd', alpha=.8)
        axes[2].set_yticks(ypos, [f'{names[j]} ({calls[0, j]})' for j in other], fontsize=7)
        axes[2].axvline(error[:, names.index('global60')].mean(), color='#d62728',
                        ls='--', label='Global60 mean')
        axes[2].axvline(error[:, ix50].mean(), color='black', ls=':', label='Global50 mean')
        axes[2].legend(fontsize=7)
    axes[2].set(xlabel='Mean RMSE; parentheses = calls', title='All recovery / swap arms')
    for ax in axes:
        ax.grid(alpha=.18)
    fig.suptitle(f'Cache cliff diagnostic | {split} | {len(rows)} reused states | exploratory')
    fig.savefig(path / f'cost_error_{split}.png', dpi=180)
    fig.savefig(path / f'cost_error_{split}.pdf')
    plt.close(fig)


def markdown(result, arms):
    lines = ['# Global50–60 缓存误差陡增诊断', '',
             '**状态：' + ('部分结果，尚未完成全部预设状态。' if not result['complete']
                          else '全部预设状态和分支已完成并通过收据校验。') + '**', '',
             '本轮复用已有输入开展机制诊断，所有调度在查看本轮输出前冻结。'
             '报告保留全部分支，不按复用测试集挑选最终方法。', '',
             '## 实验设置与边界', '',
             '- 同一观测、初始噪声和 eager BF16 后端；误差是相对 Full 的前8动作×14归一化维度 RMSE。',
             '- 标准 ACS 与嵌套删减比较总层调用数；两者可能有不同的逐层计算配额。',
             '- 恢复更新通常增加计算；等调用数交换才直接检验同成本刷新位置的作用。',
             '- 成本仅为实际动作层调用数，不是部署时延；本轮不测闭环成功率。',
             '- 数据已参与历史探索，每任务状态存在相关性；不是独立盲测或未见任务验证。',
             '- 差值为候选减对照；区间按任务均值重采样，各任务等权。'
             '区间未作多重比较校正，仅用于探索诊断。', '',
             f'计划状态数 {result["expected_states"]}，已完成 {result["completed_states"]}，'
             f'剩余 {len(result["missing_states"])}。', '']
    for split, report in result['splits'].items():
        entries = report['arms']
        g50, g60 = entries['global50']['rmse8']['mean'], entries['global60']['rmse8']['mean']
        lines += [f'## {split}：数值发现', '',
                  f'G50平均RMSE为{g50:.6f}，G60为{g60:.6f}（{g60/g50:.2f}倍）。', '',
                  '同成本嵌套删减相对标准ACS：', '']
        for budget in (52, 54, 56, 58, 60):
            nested, standard = entries[f'nested{budget}'], entries[f'global{budget}']
            comp = next(c for c in report['comparisons'] if c['candidate'] == f'nested{budget}'
                        and c['comparator'] == f'global{budget}')
            lines.append(f'- {int(nested["actual_calls"]["mean"])}次调用：'
                         f'嵌套{nested["rmse8"]["mean"]:.6f} / ACS{standard["rmse8"]["mean"]:.6f}；'
                         f'{comp["improved_states"]}/{report["states"]}个状态改善。')
        lines += ['', 'G60等调用数交换（均为138次调用）：', '']
        for count in (1, 3, 5, 10):
            value = entries[f'exchange{count}']['rmse8']['mean']
            lines.append(f'- 交换{count}对位置：RMSE {value:.6f}，'
                         f'相对G60降低{(1-value/g60)*100:.1f}%，仍为G50的{value/g50:.2f}倍。')
        lines += ['', '以上为预设全部对照的描述性结果；不是测试集选出的最终方法。', '',
                  f'## {split}：全部预设分支', '',
                  f'{report["states"]} 个状态，{report["tasks"]} 个任务，'
                  f'{report["episodes"]} 个 episode。', '',
                  '| 分支 | 实际调用 | 平均RMSE | 中位RMSE | P90 | P99 | 相对自身G50倍率中位数 | 不劣于G50状态 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for arm in arms:
            name = arm['name']; entry = report['arms'][name]; e = entry['rmse8']
            p = entry['paired_vs_global50']
            no_worse = p['improved_states'] + p['unchanged_states']
            lines.append(f'| {name} | {entry["actual_calls"]["mean"]:.0f} | {e["mean"]:.6f} | '
                         f'{e["median"]:.6f} | {e["p90"]:.6f} | {e["p99"]:.6f} | '
                         f'{entry["ratio_to_own_global50"]["median"]:.3f} | '
                         f'{no_worse}/{report["states"]} |')
        lines += ['', '### 相邻标准 ACS 档位', '',
                  '| 区间 | 减少调用 | 平均RMSE增量 | 每少一次调用的增量 | 恶化状态数 |',
                  '|---|---:|---:|---:|---:|']
        for item in report['adjacent_global_intervals']:
            lines.append(f'| {item["left"]} → {item["right"]} | {item["calls_removed"]} | '
                         f'{item["mean_error_increment"]:.6f} | '
                         f'{item["mean_error_increment_per_removed_call"]:.6f} | '
                         f'{item["paired"]["worsened_states"]}/{report["states"]} |')
        lines += ['', '### 预设对照与成本差异', '',
                  '| 候选 | 对照 | 调用差 | 任务平均RMSE差 | 任务bootstrap 95%区间 |',
                  '|---|---|---:|---:|---|']
        for item in report['comparisons']:
            low, high = item['task_cluster_bootstrap_95ci']
            lines.append(f'| {item["candidate"]} | {item["comparator"]} | '
                         f'{item["delta_calls"]:+d} | '
                         f'{item["task_weighted_mean_difference"]:+.6f} | '
                         f'[{low:+.6f}, {high:+.6f}] |')
        lines += ['', '**调用差非零的比较不能解释为同成本优势。**'
                  '完整同成本标志、逐任务数据和各状态差值见 JSON/CSV。', '',
                  f'![成本误差与逐状态曲线](cost_error_{split}.png)', '']
    lines += ['## 解释与下一步', '',
              '先比较标准ACS与同成本嵌套调度：若两者在接近成本都普遍恶化，'
              '支持继续检查当前候选类的计算量限制；若同成本误差明显分离，'
              '说明刷新布局是可研究因素。任何一种结果都不能证明所有可能调度的普适计算下界。', '',
              '恢复实验定位哪些更新值得进一步研究，但恢复后的误差下降包含增算效果；'
              '应结合等调用数交换以及表中标准/嵌套对照判断。按step成组恢复的组大小不同，'
              '不能直接按恢复后的RMSE排序宣称某个step最重要。', '',
              '若出现有希望的调度，下一步应冻结少量方案并用新episode验证，'
              '再测包含执行与调度开销的实际延迟和配对闭环SR。'
              '本轮不训练在线选择器，也不以本轮测试误差拟合刷新位置。', '',
              '## 工件', '',
              '- [完整结果](RESULTS.json)', '- [逐状态数据](per_state.csv)',
              '- [分析与输入来源](ANALYSIS_PROVENANCE.json)', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--cohort', type=Path)
    parser.add_argument('--schedules', type=Path)
    parser.add_argument('--collected', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        # Unequal task sizes must not accidentally weight large tasks more in CI.
        p = paired_cluster(np.array([1., 1., 1., -1.]), np.array([0, 0, 0, 1]))
        assert p['task_weighted_mean_difference'] == 0
        assert p['state_weighted_mean_difference'] == .5
        assert p['task_cluster_bootstrap_95ci'] == [-1., 1.]
        z = paired_cluster(np.zeros(7), np.arange(7))
        assert z['task_cluster_bootstrap_95ci'] == [0., 0.] and z['unchanged_states'] == 7
        assert summary([1, 2, 3])['median'] == 2
        print('ANALYSIS_SELF_TEST_PASSED')
        return
    root = args.root.resolve()
    cohort = args.cohort or root / 'COHORT.json'
    schedules = args.schedules or root / 'SCHEDULES.json'
    collected = args.collected or root / 'collected'
    arms, rows, error, calls, missing, provenance, expected = load(
        root, cohort, schedules, collected, args.allow_partial)
    output = args.output or (root / 'partial' if args.allow_partial else root)
    if args.allow_partial:
        assert output.resolve() != root, 'Partial outputs must use a separate directory'
    output.mkdir(parents=True, exist_ok=True)
    result = dict(complete=not missing, expected_states=expected, completed_states=len(rows),
                  missing_states=missing, exploratory=True, selection_performed=False,
                  metric='Per-state first8 x14 normalized action RMSE vs same-backend Full',
                  cost='Actual observed action-layer calls; not measured latency', splits={})
    for split in sorted({row['split'] for row in rows}):
        selected = np.array([row['split'] == split for row in rows])
        selected_rows = [row for row in rows if row['split'] == split]
        result['splits'][split] = describe(arms, selected_rows, error[selected], calls[selected])
        plot(output, arms, selected_rows, error[selected], calls[selected], split)
    dump(output / 'RESULTS.json', result)
    with (output / 'per_state.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['split', 'state_id', 'task_index', 'episode_index', 'frame_index',
                         'arm', 'family', 'actual_calls', 'rmse8', 'ratio_to_own_global50'])
        ix50 = [arm['name'] for arm in arms].index('global50')
        for i, row in enumerate(rows):
            for j, arm in enumerate(arms):
                writer.writerow([row['split'], row['id'], row['task_index'], row['episode_index'],
                                 row['frame_index'], arm['name'], arm.get('family', ''), calls[i, j],
                                 error[i, j], error[i, j] / error[i, ix50]])
    (output / 'REPORT_ZH.md').write_text(markdown(result, arms))
    dump(output / 'ANALYSIS_PROVENANCE.json', dict(
        script_sha256=sha(Path(__file__)), manifest_sha256=sha(root / 'MANIFEST.json'),
        cohort_sha256=sha(cohort), schedules_sha256=sha(schedules),
        verified_state_receipts=provenance, bootstrap=dict(repeats=BOOTSTRAP_REPEATS,
        seed=BOOTSTRAP_SEED, unit='task means, equal task weight'),
        outputs={path.name: sha(path) for path in output.iterdir()
                 if path.is_file() and (path.name in ['RESULTS.json', 'per_state.csv', 'REPORT_ZH.md']
                                       or path.name.startswith('cost_error_'))}))
    print(json.dumps(dict(complete=not missing, states=len(rows), arms=len(arms),
                          output=str(output)), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
