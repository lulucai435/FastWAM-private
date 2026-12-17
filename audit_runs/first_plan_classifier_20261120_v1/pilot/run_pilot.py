"""CPU-only first-plan rescue classifier on existing causal prefix features.

This pilot freezes three model families and lambda=1, threshold=.5. It does not
select thresholds, use failed-but-untested scenes as negatives, or run a policy.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parents[1]
LAMBDA = 1.0
THRESHOLD = .5
FAMILIES = ('task_only', 'state', 'state_world_residual')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def build_dataset():
    baseline_path = AUDITS / 'corrected_budget_sr_20261109_v1/results/EPISODES.csv'
    intervention_path = AUDITS / 'all_rescue_mechanisms_20261120_v1/ALL_INTERVENTIONS.json'
    fixed97 = {(r['task'], r['pair_sha256']): r for r in csv.DictReader(baseline_path.open())
               if r['method'] == 'terminal_plain_b97_cg'}
    assert len(fixed97) == 120
    first = {(r['task'], r['scene_key'].split(':', 1)[1]): r for r in read(intervention_path)
             if r['high_indices0'] == [0]}
    sources = {str(baseline_path): sha(baseline_path), str(intervention_path): sha(intervention_path)}
    rows, excluded = [], []
    for path in sorted((AUDITS / 'world_action_dynamic_20261110_v1/runs').glob('*/baseline/episodes/*.json')):
        episode = read(path)
        key = (episode['task'], episode['pair_sha256'])
        assert key in fixed97
        low = fixed97[key]
        assert int(low['scene_seed']) == episode['scene_seed']
        assert int(low['episode_id']) == episode['episode_id']
        assert sha(episode['pair_path']) == key[1]
        p = episode['plans'][0]
        assert p['planning_index'] == 0 and p['prefix_calls'] == 33
        features = p['selector_features']
        assert {k: len(features[k]) for k in ('input', 'prefix', 'motion', 'world_raw', 'residual_raw', 'interaction_raw')} == {
            'input': 14, 'prefix': 19, 'motion': 8, 'world_raw': 2, 'residual_raw': 2, 'interaction_raw': 2}
        assert features['interaction_raw'] == [0., 0.]
        sources[str(path)] = sha(path)
        sources[episode['pair_path']] = key[1]
        label_source = 'original_fixed97_success'
        if low['success'] == '1':
            label = 0
        elif key in first and first[key]['intervention_success']:
            trial = first[key]
            assert not trial['baseline_success']
            intervention = read(trial['intervention_path'])
            assert sha(trial['intervention_path']) == trial['intervention_sha256']
            assert intervention['success'] is True
            assert [x['budget'] for x in intervention['plans']] == [165] + [97] * (len(intervention['plans']) - 1)
            assert intervention['pair_sha256'] == key[1]
            sources[trial['intervention_path']] = trial['intervention_sha256']
            label = 1
            label_source = trial['intervention_path']
        else:
            excluded.append(dict(task=key[0], scene=episode['episode_id'], pair_sha256=key[1],
                reason='Original97 failed, no confirmed first-plan rescue label in frozen catalog; not a negative',
                source=str(path)))
            continue
        rows.append(dict(task=key[0], scene=episode['episode_id'], scene_seed=episode['scene_seed'],
            pair_sha256=key[1], scene_key=key[0] + ':' + key[1], label=label,
            label_source=label_source, feature_source=str(path), feature_source_sha256=sha(path),
            feature_plan_index0=0, feature_boundary='After33 shared prefix calls, before choosing97/165 suffix',
            features={k: features[k] for k in ('input', 'prefix', 'motion', 'world_raw', 'residual_raw')}))
    assert len(rows) == 19 and sum(r['label'] for r in rows) == 3
    assert len({r['scene_key'] for r in rows}) == 19
    assert [(r['task'], r['scene']) for r in excluded] == [('click_alarmclock', 1)]
    return dict(rows=rows, excluded=excluded, sources=sources, samples=19, positives=3, negatives=16,
        label_semantics='1=observed97failure rescued by first165 then97; 0=original97success',
        not_estimated='Negative-label false positives do not have measured first-upgrade outcomes here; not all are harm',
        feature_origin='Old shared33 prefix runtime; a proxy experiment, not deployable on unchanged whole-loop ACS')


def matrix(rows, family):
    tasks = sorted({r['task'] for r in rows})
    if family == 'task_only':
        return np.array([[float(r['task'] == t) for t in tasks] for r in rows]), ['task:' + t for t in tasks]
    keys = ['input', 'prefix', 'motion']
    if family == 'state_world_residual':
        keys += ['world_raw', 'residual_raw']
    names = [f'{k}:{j}' for k in keys for j in range(len(rows[0]['features'][k]))]
    values = np.array([[v for k in keys for v in r['features'][k]] for r in rows], dtype=float)
    assert np.isfinite(values).all()
    return values, names


def fit_predict(train_x, train_y, test_x):
    mean = train_x.mean(0)
    std = train_x.std(0)
    active = std > 1e-12
    x = (train_x[:, active] - mean[active]) / std[active]
    test = (test_x[:, active] - mean[active]) / std[active]
    if len(np.unique(train_y)) != 2:
        return np.repeat(float(train_y.mean()), len(test)), dict(single_class=True, active_columns=int(active.sum()))
    # Class-balanced summed loss: each class has half the training sample mass.
    weights = np.array([len(train_y)/(2 * np.count_nonzero(train_y == y)) for y in train_y])
    design = np.column_stack([np.ones(len(x)), x])
    def objective(theta):
        logits = design @ theta
        loss = np.sum(weights * (np.logaddexp(0., logits) - train_y * logits))
        loss += .5 * LAMBDA * np.sum(theta[1:]**2)
        gradient = design.T @ (weights * (expit(logits) - train_y))
        gradient[1:] += LAMBDA * theta[1:]
        return float(loss), gradient
    solved = minimize(objective, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B',
                      options=dict(maxiter=1000, ftol=1e-12, gtol=1e-8))
    assert solved.success, solved.message
    score = expit(np.column_stack([np.ones(len(test)), test]) @ solved.x)
    return score, dict(single_class=False, active_columns=int(active.sum()),
                       converged=bool(solved.success), iterations=int(solved.nit))


def metrics(y, scores):
    selected = scores >= THRESHOLD
    positives, negatives = scores[y == 1], scores[y == 0]
    auc = float(np.mean((positives[:, None] > negatives) + .5 * (positives[:, None] == negatives)))
    # Ties enter AP as one group; no favorable within-tie ordering.
    ap = 0.
    seen = seen_pos = 0
    for v in sorted(set(scores), reverse=True):
        group = scores == v
        count_pos = int(np.sum(y[group]))
        seen += int(group.sum())
        seen_pos += count_pos
        ap += count_pos / int(y.sum()) * seen_pos / seen
    tp = int(np.sum(selected & (y == 1)))
    fp = int(np.sum(selected & (y == 0)))
    return dict(samples=len(y), rescue_total=int(y.sum()), rescue_selected=tp,
        rescue_missed=int(y.sum()) - tp, original_success_total=int((y == 0).sum()),
        original_success_selected_for_upgrade=fp, upgrade_total=int(selected.sum()),
        precision=tp/(tp+fp) if tp+fp else None, rescue_recall=tp/int(y.sum()),
        roc_auc=auc, average_precision=float(ap), threshold=THRESHOLD,
        false_positive_outcome='Unnecessary upgrade according to low-budget sufficiency; actual harm unknown')


def evaluate(dataset, group_by):
    rows = dataset['rows']
    y = np.array([r['label'] for r in rows])
    groups = np.array([r[group_by] for r in rows])
    results, predictions = {}, []
    for family in FAMILIES:
        x, columns = matrix(rows, family)
        scores = np.full(len(rows), np.nan)
        folds = []
        for group in sorted(set(groups)):
            test = groups == group
            train = ~test
            scores[test], fit = fit_predict(x[train], y[train], x[test])
            assert set(groups[train]).isdisjoint(set(groups[test]))
            folds.append(dict(heldout=group, training_count=int(train.sum()), testing_count=int(test.sum()), **fit))
        assert np.isfinite(scores).all()
        results[family] = dict(**metrics(y, scores), feature_count=len(columns), columns=columns, folds=folds)
        for row, score in zip(rows, scores):
            predictions.append(dict(validation=group_by, family=family, task=row['task'], scene=row['scene'],
                scene_key=row['scene_key'], label=row['label'], score=float(score),
                upgrade=bool(score >= THRESHOLD), feature_source=row['feature_source']))
    return results, predictions


def main():
    dataset = build_dataset()
    protocol = dict(model='L2 logistic regression; unpenalized intercept', lambda_l2=LAMBDA,
        objective='sum class-balanced logistic loss + lambda/2 * squared coefficient norm',
        train_weights='Each class receives n_train/2 total weight', threshold=THRESHOLD,
        scaling='Per-column mean/std fit only on training scenes; zero-variance training columns removed',
        families=list(FAMILIES), primary_validation='Leave one complete task:pairSHA scene out',
        sanity_validation='Leave one task out', dropped='Cold-start interaction_raw is identically zero',
        no_tuning=True, no_gpu=True, no_new_rollouts=True, no_accuracy_model_selection=True)
    write(ROOT / 'PROTOCOL.json', protocol)
    write(ROOT / 'DATASET.json', dataset)
    scene, scene_predictions = evaluate(dataset, 'scene_key')
    task, task_predictions = evaluate(dataset, 'task')
    predictions = scene_predictions + task_predictions
    with (ROOT / 'OOF_PREDICTIONS.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    result = dict(protocol=protocol, samples=19, positives=3, negatives=16,
        excluded=dataset['excluded'], scene_held_out=scene, task_held_out=task,
        scope='Exploratory first-plan sufficiency/rescue classification; not measured rollout SR or deployed rule')
    write(ROOT / 'RESULTS.json', result)
    lines = ['# 首次plan是否需要升级：现成19场景CPU试验', '',
        '复用旧共享33前缀读出的初始状态特征，没有新增GPU推理或rollout。原120场景中可匹配20例：16例固定97成功，3例首次165后续97能救回；闹钟scene1的升级标签未知，排除而不标负。', '',
        '每个初始场景只取第1次plan一行；禁止使用后续动作、当前完整165输出或轨迹结局作输入。固定L2逻辑回归、λ=1、类别平衡、阈值0.5，标准化只用训练场景。没有按结果调阈值或挑模型。', '',
        '|验证|特征|抓到救回/3|误升原成功/16|总选择升级|AUC|AP|', '|---|---|---:|---:|---:|---:|---:|']
    for label, output in [('留初始场景', scene), ('留任务', task)]:
        for family, m in output.items():
            lines.append(f"|{label}|{family}|{m['rescue_selected']}/3|{m['original_success_selected_for_upgrade']}/16|{m['upgrade_total']}/19|{m['roc_auc']:.3f}|{m['average_precision']:.3f}|")
    lines += ['', 'state=input14+prefix19+motion8；state_world_residual再加world_raw2和residual_raw2。首plan的interaction_raw恒为零，已剔除。', '',
        '误升原成功表示原本97已经足够，却仍选择加算；这不是已测的伤害数，因为这些场景不一定有对应的升级结局。分类器训练可以直接利用固定97成功作为“不需要升级”监督，但部署收益仍需对被选中的场景实测。', '',
        '只有3个救回正例，且来自2类任务。该试验只能检验初始表征是否有可用区分线索，不能当成新场景泛化或真实SR提升。留任务结果单独保留，用于观察任务相关性。', '',
        '旧特征在33次公共前缀后取得。这里是离线代理试验，不能直接声称它可部署在未经修改的整图97/165路径，也不能把分类分数当校准的救回概率。若推进部署，优先使用原生视频prefill世界表征，或另行验证共享前缀路由的数值与成本。', '',
        '[逐例留出预测](OOF_PREDICTIONS.csv) · [来源和标签](DATASET.json) · [完整结果](RESULTS.json)', '']
    (ROOT / 'REPORT_ZH.md').write_text('\n'.join(lines))
    files = {str(p): sha(p) for p in ROOT.iterdir() if p.is_file() and p.name != 'MANIFEST.json'}
    files.update(dataset['sources'])
    write(ROOT / 'MANIFEST.json', dict(files=files, no_gpu=True, no_new_rollouts=True))
    print(json.dumps({k: {f: {a: m[a] for a in ('rescue_selected','original_success_selected_for_upgrade','roc_auc','average_precision')} for f,m in v.items()} for k,v in [('scene',scene),('task',task)]}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
