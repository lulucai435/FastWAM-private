"""Fit train-only thresholds and causally replay stored teacher observations.

Replay commits the previously SELECTED97/165 action, not always teacher165.
It fixes observations, so it cannot establish closed-loop SR or true speed.
"""
from collections import defaultdict
import importlib.util
import sys
import numpy as np
from common import ROOT, SOURCE, read, write, sha
from decision import predict, decide, revision_summary

sys.path.insert(0, str(SOURCE))
spec = importlib.util.spec_from_file_location('frozen_signal_fit', SOURCE / 'analyze.py')
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
old.GROUPS['revision'] = ('plan_revision',)


def load():
    receipt = read(SOURCE / 'collection/COMPLETE.json'); rows = []
    for c in read(SOURCE / 'COHORT.json')['rows']:
        folder = SOURCE / 'collection' / c['task'] / f"{c['scene_id']:04d}" / f"{c['plan_index']:04d}"
        assert sha(folder / 'COMPLETE.json') == receipt['receipts'][str(folder / 'COMPLETE.json')]
        for name, digest in read(folder / 'COMPLETE.json')['files'].items(): assert sha(folder / name) == digest
        with np.load(folder / 'FEATURES.npz', allow_pickle=False) as f: features = {k: f[k].copy() for k in f.files}
        with np.load(folder / 'ACTIONS.npz', allow_pickle=False) as a: actions = {b: a[f'action{b}'].copy() for b in (97, 165)}
        rows.append(dict(**c, f=features, actions=actions, distance=read(folder / 'LABELS.json')['distance_to165']))
    return rows


def training_fit(rows, kind):
    valid = [r for r in rows if r['plan_index'] > 0]
    m = old.fit(valid, kind, 97)
    model = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in m.items()}
    # Cost weights include each episode's first forced165 plan.
    w = old.weights(rows); valid_ix = [i for i, r in enumerate(rows) if r['plan_index'] > 0]
    scores = old.predict(m, valid); forced = sum(w[i] for i, r in enumerate(rows) if r['plan_index'] == 0)
    desired = 41 / 68
    unique = np.unique(scores)
    candidates = np.r_[np.nextafter(unique[0], -np.inf), unique]
    high_mass = np.asarray([forced + sum(w[i] for i, score in zip(valid_ix, scores) if score > t) for t in candidates])
    best = min(range(len(candidates)), key=lambda i: (abs(high_mass[i] - desired), high_mass[i]))
    threshold = float(candidates[best])
    return dict(model=model, threshold=threshold, target_mean_calls=138,
                training_mean_calls=float(97 + 68 * high_mass[best]),
                random_high_probability=float((desired - forced) / (1 - forced)),
                training_episodes=sorted({r['episode'] for r in rows}), threshold_data='training_only')


def replay(rows, kind, fitted):
    grouped = defaultdict(list)
    for r in rows: grouped[r['episode']].append(r)
    entries = []
    for episode, seq in grouped.items():
        seq.sort(key=lambda r: r['plan_index']); previous = None; trace = []
        for r in seq:
            baseline = r['f']['baseline41']
            revision = revision_summary(r['f']['cached_clean8'], previous) if previous is not None else np.zeros(4)
            x = np.r_[baseline, revision] if kind == 'revision' else baseline
            budget, score, reason = decide(fitted['model'], fitted['threshold'], x, previous is not None)
            trace.append(dict(plan_index=r['plan_index'], budget=budget, score=score, reason=reason,
                              distance97=r['distance']['97'], features=x.tolist()))
            previous = r['actions'][budget].copy()
        valid = trace[1:]; count = sum(t['budget'] == 165 for t in valid)
        selected = sum(t['distance97'] for t in valid if t['budget'] == 97) / len(trace)
        # Exact count-matched random expectation conditional on this episode's
        # realized count on FIXED observations; not a closed-loop random policy.
        expected = (1 - count / len(valid)) * sum(t['distance97'] for t in valid) / len(trace)
        entries.append(dict(task=seq[0]['task'], episode=episode, plans=len(trace), trace=trace,
            selected_distance=selected, random_expected_distance=expected, advantage=expected - selected,
            mean_calls=float(np.mean([t['budget'] for t in trace])),
            switches=sum(a['budget'] != b['budget'] for a, b in zip(trace, trace[1:]))))
    expected = old.macro(entries, 'random_expected_distance')
    return dict(episodes=entries, mean_calls=old.macro(entries, 'mean_calls'),
                relative_reduction_pct=100 * old.macro(entries, 'advantage') / expected if expected else None,
                selected_distance=old.macro(entries, 'selected_distance'),
                random_expected_distance=expected, advantage=old.macro(entries, 'advantage'))


def main():
    out = ROOT / 'deployment'; assert not (out / 'COMPLETE.json').exists(), 'Do not refit deployed controller'
    rows = load(); train = [r for r in rows if r['scene_id'] in (0, 1, 2)]; cal = [r for r in rows if r['scene_id'] == 3]
    assert (len(train), len(cal)) == (293, 107)
    # Verify the overlap convention against stored discovery signals.
    previous = None; episode = None
    for r in rows:
        if r['episode'] != episode: previous = None; episode = r['episode']
        if previous is not None:
            np.testing.assert_allclose(revision_summary(r['f']['cached_clean8'], previous), r['f']['plan_revision'], rtol=2e-6, atol=1e-7)
        previous = r['actions'][165]
    models = {}; report = {}
    for kind in ('baseline', 'revision'):
        fitted = training_fit(train, kind); models[kind] = fitted
        result = {}
        for name, key, values in [('held_scene', 'scene_id', (0, 1, 2)), ('held_task', 'task', sorted({r['task'] for r in train}))]:
            entries = []; folds = []
            for value in values:
                fit_rows = [r for r in train if r[key] != value]; held = [r for r in train if r[key] == value]
                f = training_fit(fit_rows, kind)
                assert not set(f['training_episodes']) & {r['episode'] for r in held}
                entries += replay(held, kind, f)['episodes']
                folds.append(dict(held=value, threshold=f['threshold'], training_episodes=f['training_episodes']))
            expected = old.macro(entries, 'random_expected_distance')
            result[name] = dict(mean_calls=old.macro(entries, 'mean_calls'),
                relative_reduction_pct=100 * old.macro(entries, 'advantage') / expected,
                episodes=entries, folds=folds)
        result['development'] = replay(cal, kind, fitted)
        report[kind] = result
    fitted = dict(models=models, random_high_probability=models['revision']['random_high_probability'],
        low=97, high=165, target=138, alpha=100, train_scenes=[0, 1, 2],
        features='baseline41 plus revision4', target_label='log(max token RMS97vs165+1e-6)',
        source_manifest_sha256=sha(SOURCE / 'MANIFEST.json'),
        source_collection_sha256=sha(SOURCE / 'collection/COMPLETE.json'),
        calibration_and_test_used_for_fitting=False)
    write(out / 'FIT.json', fitted); write(out / 'CAUSAL_REPLAY.json', report)
    lines = ['# 逐plan阈值预算器：已有观测上的因果回放', '',
        '所有模型与阈值只使用scene0/1/2。scene3仅报告开发诊断。每次决策只用当前前缀与上一份实际所选97/165计划；不按整条轨迹排序。', '',
        '回放仍固定teacher165的观测，不能代替闭环。随机偏差参照只在这些固定观测上按实际高预算次数计算；不能当作闭环随机SR。', '',
        '| 方法 | 留场景实际调用/偏差降低% | 留任务实际调用/偏差降低% | 开发实际调用/偏差降低% |', '|---|---:|---:|---:|']
    for kind, result in report.items():
        cells = [f"{result[k]['mean_calls']:.2f} / {result[k]['relative_reduction_pct']:+.2f}%" for k in ('held_scene', 'held_task', 'development')]
        lines.append('| ' + kind + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', '实际成本漂移必须在闭环继续报告。当前只把动作偏差作为难度代理，最终以完整rollout成功率与实际耗时判断。']
    (out / 'REPORT_ZH.md').write_text('\n'.join(lines) + '\n')
    write(out / 'COMPLETE.json', dict(fit_sha256=sha(out / 'FIT.json'), report_sha256=sha(out / 'CAUSAL_REPLAY.json'),
        source_collection_sha256=sha(SOURCE / 'collection/COMPLETE.json'), status='frozen_for_exploratory_closed_loop'))
    print((out / 'REPORT_ZH.md').read_text())


if __name__ == '__main__': main()
