"""Prespecified signal discovery: within-trajectory association and grouped prediction.

All outputs are developmental proxy diagnostics, not SR/deployment evidence.
"""
from collections import defaultdict
import numpy as np
from signal_common import ROOT, read, write, sha

GROUPS = {
    'baseline': (),
    'hidden_world': ('temporal_hidden', 'denoise_hidden'),
    'action_world': ('temporal_action', 'denoise_action'),
    'temporal_action': ('temporal_action',),
    'denoise_action': ('denoise_action',),
    'action_controls': ('cached_convergence', 'plan_revision'),
}
RAW = {
    'temporal_hidden_peak': ('temporal_hidden', 1),
    'temporal_action_peak': ('temporal_action', 1),
    'denoise_action_peak': ('denoise_action', 1),
    'cached_convergence_peak': ('cached_convergence', 1),
    'plan_revision_peak': ('plan_revision', 1),
}


def ranks(x):
    x = np.asarray(x); result = np.zeros(len(x), float)
    order = np.argsort(x, kind='stable'); start = 0
    while start < len(x):
        end = start + 1
        while end < len(x) and x[order[end]] == x[order[start]]: end += 1
        result[order[start:end]] = (start + end - 1) / 2
        start = end
    return result


def spearman(a, b):
    x, y = ranks(a), ranks(b)
    if np.std(x) == 0 or np.std(y) == 0: return None
    return float(np.corrcoef(x, y)[0, 1])


def macro(entries, field):
    tasks = sorted({e['task'] for e in entries}); values = []
    for task in tasks:
        vals = [e[field] for e in entries if e['task'] == task and e[field] is not None]
        if vals: values.append(np.mean(vals))
    return float(np.mean(values)) if values else None


def weights(rows):
    groups = defaultdict(list)
    for i, r in enumerate(rows): groups[(r['task'], r['episode'])].append(i)
    w = np.zeros(len(rows)); tasks = {r['task'] for r in rows}
    for (task, episode), ix in groups.items():
        n = sum(t == task for t, _e in groups)
        w[ix] = 1 / (len(tasks) * n * len(ix))
    assert np.isclose(w.sum(), 1)
    return w


def matrix(rows, kind):
    return np.asarray([np.concatenate([r['f']['baseline41']] + [r['f'][key] for key in GROUPS[kind]]) for r in rows], float)


def fit(train, kind, budget):
    x = matrix(train, kind); w = weights(train); mean = w @ x
    std = np.sqrt(w @ ((x - mean) ** 2)); std[std < 1e-12] = 1
    z = (x - mean) / std; y = np.log(np.asarray([r['distance'][str(budget)] for r in train]) + 1e-6)
    intercept = w @ y; wn = w * len(train)
    coefficient = np.linalg.solve(z.T @ (wn[:, None] * z) + 100. * np.eye(z.shape[1]), z.T @ (wn * (y - intercept)))
    return dict(mean=mean, std=std, coefficient=coefficient, intercept=intercept, kind=kind)


def predict(model, rows):
    return (matrix(rows, model['kind']) - model['mean']) / model['std'] @ model['coefficient'] + model['intercept']


def association(rows, scores, budget=97):
    groups = defaultdict(list)
    for i, r in enumerate(rows): groups[r['episode']].append(i)
    entries = []
    for episode, ix in groups.items():
        x = np.asarray(scores)[ix]; y = np.asarray([rows[i]['distance'][str(budget)] for i in ix])
        # Valid rows exclude plan0, which is fixed165 in this offline bookkeeping.
        n = len(ix); high = max(0, min(n, int(np.floor((n + 1) * 41 / 68)) - 1))
        chosen = np.zeros(n, bool); chosen[np.argsort(-x, kind='stable')[:high]] = True
        selected = float(np.mean(np.where(chosen, 0., y)))
        random = float((1 - high / n) * y.mean())
        quartile = max(1, n // 4); order = np.argsort(x, kind='stable')
        entries.append(dict(task=rows[ix[0]]['task'], episode=episode, count=n,
            spearman=spearman(x, y), selected_distance=selected, random_expected_distance=random,
            advantage=random - selected, mean_distance_low_score=float(y[order[:quartile]].mean()),
            mean_distance_high_score=float(y[order[-quartile:]].mean()), high_count=high))
    return dict(within_episode_spearman=macro(entries, 'spearman'),
                same_count_advantage=macro(entries, 'advantage'), selected_distance=macro(entries, 'selected_distance'),
                random_expected_distance=macro(entries, 'random_expected_distance'), episodes=entries)


def load():
    receipt = read(ROOT / 'collection/COMPLETE.json'); rows = []
    for row in read(ROOT / 'COHORT.json')['rows']:
        folder = ROOT / 'collection' / row['task'] / f"{row['scene_id']:04d}" / f"{row['plan_index']:04d}"
        assert sha(folder / 'COMPLETE.json') == receipt['receipts'][str(folder / 'COMPLETE.json')]
        for name, digest in read(folder / 'COMPLETE.json')['files'].items(): assert sha(folder / name) == digest
        meta = read(folder / 'FEATURES_COMPLETE.json')
        if not meta['history_valid']: continue
        with np.load(folder / 'FEATURES.npz', allow_pickle=False) as saved:
            features = {k: saved[k].copy() for k in saved.files}
        lab = read(folder / 'LABELS.json')
        assert lab['features_sha256'] == meta['features_sha256'] and lab['teacher_exact']
        rows.append(dict(**row, f=features, distance=lab['distance_to165']))
    return rows


def main():
    rows = load(); train = [r for r in rows if r['scene_id'] in (0, 1, 2)]; cal = [r for r in rows if r['scene_id'] == 3]
    raw = {}
    for name, (key, column) in RAW.items():
        raw[name] = {split: {str(b): association(data, [r['f'][key][column] for r in data], b) for b in (97, 138)}
                     for split, data in [('train', train), ('calibration', cal)]}
    models = {}
    for kind in GROUPS:
        result = {}
        for budget in (97, 138):
            folds = {}
            for split_name, group_key, values in [('held_scene', 'scene_id', (0, 1, 2)),
                                                   ('held_task', 'task', sorted({r['task'] for r in train}))]:
                predictions = np.empty(len(train))
                for value in values:
                    fit_rows = [r for r in train if r[group_key] != value]
                    ix = [i for i, r in enumerate(train) if r[group_key] == value]
                    assert not {r['episode'] for r in fit_rows} & {train[i]['episode'] for i in ix}
                    model = fit(fit_rows, kind, budget)
                    predictions[ix] = predict(model, [train[i] for i in ix])
                folds[split_name] = association(train, predictions, budget)
            model = fit(train, kind, budget)
            folds['calibration'] = association(cal, predict(model, cal), budget)
            result[str(budget)] = folds
        models[kind] = result
    out = ROOT / 'analysis'; out.mkdir(exist_ok=True)
    evidence = dict(raw=raw, models=models, valid_train=len(train), valid_calibration=len(cal),
        predictor_alpha=100, no_hyperparameter_search=True, no_confirmation_access=True,
        calibration_is_development_not_blind_confirmation=True,
        primary_candidate='action_world', capacity_matched_controls=['hidden_world', 'action_controls'],
        primary_target='Low-budget maximum per-token action RMS disagreement from165, executed8 tokens',
        limits=['Offline ranks inspect complete episode score ordering; not an online policy.',
                'Action head projection omits downstream nonlinear response; not an exact suffix sensitivity.',
                'All states are fromteacher165 trajectories; noSR or deployment speed improvement measured.'])
    write(out / 'RESULTS.json', evidence)
    lines = ['# 世界读取的动作方向信号探索', '',
             f'完成400个既有开发状态；有效训练{len(train)}、校准{len(cal)}。没有新增SR rollout，没有访问确认集。', '',
             '主要改动：将世界读取变化经attention输出投影和gate后，再通过线性动作头投影到14维动作方向。比较同维度的隐藏变化信号、动作收敛/重规划控制信号。它是局部读出，未覆盖后续非线性层。', '',
             '下表为97相对165的执行动作偏差诊断；优势为等数量高预算分配下，相对随机的平均偏差减少量，正值更好。完整episode排序为离线分析，不是已部署预算控制器。', '',
             '| 方法 | 留场景优势 | 留任务优势 | 校准优势 | 校准轨迹内相关 |', '|---|---:|---:|---:|---:|']
    for kind, result in models.items():
        d = result['97']; v = [d[x]['same_count_advantage'] for x in ('held_scene', 'held_task', 'calibration')]
        corr=d['calibration']['within_episode_spearman']; corr='NA' if corr is None else f'{corr:.3f}'
        lines.append(f"| {kind} | {v[0]:+.7f} | {v[1]:+.7f} | {v[2]:+.7f} | {corr} |")
    lines += ['', '| 原始信号（不训练） | 训练轨迹内相关 | 校准轨迹内相关 |', '|---|---:|---:|']
    for name, d in raw.items():
        a = d['train']['97']['within_episode_spearman']; b = d['calibration']['97']['within_episode_spearman']
        a='NA' if a is None else f'{a:.3f}'; b='NA' if b is None else f'{b:.3f}'
        lines.append(f'| {name} | {a} | {b} |')
    lines += ['', '正向结果最多支持继续开发候选信号，不能称为独立确认或动态SR收益；负向结果同样保留。先看信号本身及相对简单控制的增量，再决定是否值得进闭环。']
    (out / 'REPORT_ZH.md').write_text('\n'.join(lines) + '\n')
    write(out / 'COMPLETE.json', dict(collection_sha256=sha(ROOT / 'collection/COMPLETE.json'),
          files={str(out / n): sha(out / n) for n in ('RESULTS.json', 'REPORT_ZH.md')}))
    write(ROOT / 'jobs/COMPLETE.json', dict(status='complete', states=400, report=str(out / 'REPORT_ZH.md')))
    print((out / 'REPORT_ZH.md').read_text(), flush=True)


if __name__ == '__main__': main()
