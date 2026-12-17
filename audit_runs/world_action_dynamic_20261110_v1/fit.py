"""CPU-only, task-grouped development screen for signed compute value.

This program rejects test rows. Validation predictions calibrate a cost threshold
without consulting their errors; validation remains exposed development data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
METHODS = ('baseline', 'plus_interaction', 'plus_world', 'plus_residual',
           'interaction_only', 'motion_only')
RAW_GROUP = {'plus_interaction': 'interaction_raw', 'interaction_only': 'interaction_raw',
             'plus_world': 'world_raw', 'plus_residual': 'residual_raw'}
LOW, HIGH, TARGET = 97, 165, 138
WIDTHS = dict(input=14, prefix=19, motion=8, interaction_raw=2, world_raw=2,
              residual_raw=2, errors_rmse8=2, errors_rmse32=2)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def finite(value, ndim=None):
    value = np.asarray(value, dtype=np.float64)
    if (ndim is not None and value.ndim != ndim) or not np.isfinite(value).all():
        raise ValueError('Invalid shape or non-finite array')
    return value


def validate(data, rows):
    n = len(rows)
    for name, width in WIDTHS.items():
        value = finite(data[name], 2)
        if value.shape != (n, width):
            raise ValueError(f'{name} must have shape {(n, width)}')
        if (name.endswith('_raw') or name.startswith('errors_')) and np.any(value < 0):
            raise ValueError(f'{name} must be nonnegative; signed gains are derived later')
    if not np.all(np.asarray(data['world_raw'])[:, 1] == 1):
        raise ValueError('world_raw is visible layer2 V RMS with denominator one')
    splits = np.asarray([row['split'] for row in rows])
    if set(splits.tolist()) != {'train', 'validation'}:
        raise ValueError('Only train and validation are permitted; no test access')
    if len({row['state_id'] for row in rows}) != n:
        raise ValueError('Duplicate state IDs')
    groups = np.asarray([str(row['task_name']) for row in rows])
    train, validation = np.flatnonzero(splits == 'train'), np.flatnonzero(splits == 'validation')
    if len(set(groups[train])) < 4:
        raise ValueError('Nested task CV needs at least four training tasks')
    episodes = {s: {(row['task_name'], str(row['episode_index'])) for row in rows if row['split'] == s}
                for s in ('train', 'validation')}
    if episodes['train'] & episodes['validation']:
        raise ValueError('Episode leakage between train and validation')
    return train, validation, groups


def fit_preprocessor(data, indices, method):
    if method not in METHODS or not len(indices):
        raise ValueError('Invalid method or empty training fold')
    floors = {}
    if method in RAW_GROUP:
        name = RAW_GROUP[method]
        floors[name] = max(1e-8, 0.01 * float(np.median(np.asarray(data[name])[indices, 1])))
    return dict(method=method, denominator_floors=floors, fit_scope='training_fold_only')


def feature_matrix(data, indices, preprocessing):
    method = preprocessing['method']
    parts = []
    if method == 'baseline' or method.startswith('plus_'):
        parts += [finite(data[name], 2)[indices] for name in ('input', 'prefix', 'motion')]
    elif method == 'motion_only':
        parts += [finite(data['motion'], 2)[indices]]
    if method in RAW_GROUP:
        name = RAW_GROUP[method]
        raw = finite(data[name], 2)[indices]
        floor = preprocessing['denominator_floors'][name]
        parts += [(raw[:, 0] / np.maximum(raw[:, 1], floor))[:, None]]
    if not parts:
        raise ValueError('Unknown feature construction')
    return np.concatenate(parts, axis=1)


def fit_candidates(data, gain, indices, method, alphas=ALPHAS):
    """One training-fold standardizer/eigendecomposition for the fixed alpha grid."""
    preprocessing = fit_preprocessor(data, indices, method)
    x = feature_matrix(data, indices, preprocessing)
    y = finite(gain, 1)[indices]
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-12] = 1.0
    z = (x - mean) / scale
    intercept = float(y.mean())
    eigenvalues, eigenvectors = np.linalg.eigh(z.T @ z)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    rotated = eigenvectors.T @ (z.T @ (y - intercept))
    models = {}
    for alpha in alphas:
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError('Ridge alpha must be finite and positive')
        coefficient = eigenvectors @ (rotated / (eigenvalues + alpha))
        models[float(alpha)] = dict(method=method, alpha=float(alpha), preprocessing=preprocessing,
            mean=mean.tolist(), scale=scale.tolist(), coefficient=coefficient.tolist(),
            intercept=intercept, training_rows=len(indices), features=x.shape[1],
            standardizer_fit_scope='training_fold_only')
    return models


def predict(model, data, indices):
    x = feature_matrix(data, indices, model['preprocessing'])
    return ((x - np.asarray(model['mean'])) / np.asarray(model['scale']) @
            np.asarray(model['coefficient']) + model['intercept'])


def select_alpha(data, gain, groups, indices, method, alphas=ALPHAS):
    """Leave one training task out; all feature preprocessing refits per fold."""
    indices = np.asarray(indices, dtype=np.int64)
    unique = sorted(set(groups[indices].tolist()))
    if len(unique) < 3:
        raise ValueError('Inner CV needs at least three training tasks')
    predictions = {float(a): np.empty(len(indices), dtype=np.float64) for a in alphas}
    losses = {float(a): [] for a in alphas}
    for group in unique:
        hold = groups[indices] == group
        fitted = fit_candidates(data, gain, indices[~hold], method, alphas)
        for alpha, model in fitted.items():
            prediction = predict(model, data, indices[hold])
            predictions[alpha][hold] = prediction
            losses[alpha].append(dict(held_out_task=group, rows=int(hold.sum()),
                mse=float(np.mean((prediction - gain[indices[hold]]) ** 2))))
    scores = [dict(alpha=float(a), task_macro_mse=float(np.mean([r['mse'] for r in losses[float(a)]])),
                   folds=losses[float(a)]) for a in alphas]
    selected = min(scores, key=lambda row: (row['task_macro_mse'], -row['alpha']))['alpha']
    return selected, scores, predictions[selected]


def calibrate_threshold(predicted_gain, target=TARGET):
    """Cost-only calibration, strict > ties choose low, predicted negative gain stays low."""
    scores = finite(predicted_gain, 1)
    if not len(scores) or not LOW <= target <= HIGH:
        raise ValueError('Invalid threshold calibration inputs')
    allowed = min(len(scores), int(np.floor(len(scores) * (target - LOW) / (HIGH - LOW) + 1e-12)))
    descending = np.sort(scores)[::-1]
    threshold = max(0.0, float(descending[allowed])) if allowed < len(scores) else 0.0
    high = scores > threshold
    assert high.sum() <= allowed
    return dict(threshold=threshold, penalty_lambda=threshold / (HIGH - LOW), target_mean_calls=target,
        calibration_rows=len(scores), maximum_high_count=allowed, calibrated_high_count=int(high.sum()),
        calibrated_mean_calls=float(LOW + (HIGH - LOW) * high.mean()),
        selection='Prediction quantile only; errors/gains are not calibration inputs; ties and nonpositive predictions choose low')


def nested_oof(data, gain, groups, train, method, alphas=ALPHAS):
    train = np.asarray(train, dtype=np.int64)
    predictions, choices = np.empty(len(train)), np.empty(len(train), dtype=np.int64)
    records = []
    for task in sorted(set(groups[train].tolist())):
        held = groups[train] == task
        fit_indices, held_indices = train[~held], train[held]
        alpha, cv, inner_oof = select_alpha(data, gain, groups, fit_indices, method, alphas)
        model = fit_candidates(data, gain, fit_indices, method, (alpha,))[alpha]
        prediction = predict(model, data, held_indices)
        calibration = calibrate_threshold(inner_oof)
        predictions[held] = prediction
        choices[held] = prediction > calibration['threshold']
        records.append(dict(held_out_task=task, training_tasks=sorted(set(groups[fit_indices].tolist())),
            held_out_indices=held_indices.tolist(), training_rows=len(fit_indices), alpha=alpha,
            inner_cv=[dict(alpha=x['alpha'], task_macro_mse=x['task_macro_mse']) for x in cv],
            calibration=calibration, calibration_scope='Inner OOF predictions from outer-training tasks only',
            preprocessing=model['preprocessing']))
    return predictions, choices, records


def ranks(values):
    values = finite(values, 1)
    order = np.argsort(values, kind='stable')
    result = np.empty(len(values))
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        result[order[start:end]] = (start + end - 1) / 2
        start = end
    return result


def correlation(x, y):
    x, y = finite(x, 1), finite(y, 1)
    x, y = x - x.mean(), y - y.mean()
    denominator = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(x @ y / denominator) if denominator > 0 else None


def prediction_metrics(prediction, gain):
    residual = prediction - gain
    variance = float(np.sum((gain - gain.mean()) ** 2))
    positive, negative = gain > 0, gain < 0
    return dict(mse=float(np.mean(residual ** 2)), bias=float(residual.mean()),
        pearson=correlation(prediction, gain), spearman=correlation(ranks(prediction), ranks(gain)),
        r2=1 - float(np.sum(residual ** 2)) / variance if variance > 0 else None,
        true_positive_count=int(positive.sum()), true_negative_count=int(negative.sum()),
        positive_sign_recall=float(np.mean(prediction[positive] > 0)) if positive.any() else None,
        negative_sign_recall=float(np.mean(prediction[negative] < 0)) if negative.any() else None)


def same_histogram(errors, choices, tasks, repeats=1000, seed=20261108):
    errors = finite(errors, 2)
    gain = errors[:, 0] - errors[:, 1]
    n, k = len(gain), int(np.sum(choices))
    low = float(errors[:, 0].mean())
    expected = low - (k / n) * float(gain.mean())
    oracle = low - float(np.sort(gain)[::-1][:k].sum()) / n
    selected = float(np.mean(errors[np.arange(n), choices]))
    rng = np.random.default_rng(seed)
    random_errors = [low - float(gain[rng.permutation(n)[:k]].sum()) / n for _ in range(repeats)]
    task_groups = [np.flatnonzero(tasks == t) for t in sorted(set(tasks.tolist()))]
    within_expected = low - sum(float(gain[g].mean()) * int(choices[g].sum()) for g in task_groups) / n
    within_oracle = low - sum(float(np.sort(gain[g])[::-1][:int(choices[g].sum())].sum()) for g in task_groups) / n
    within_samples = []
    for _ in range(repeats):
        reduction = sum(float(gain[rng.permutation(g)[:int(choices[g].sum())]].sum()) for g in task_groups)
        within_samples.append(low - reduction / n)
    space = expected - oracle
    return dict(high_count=k, low_count=n-k, mean_calls=LOW + (HIGH-LOW) * k/n,
        selected_rmse8=selected, random_expected_rmse8=expected, oracle_rmse8=oracle,
        improvement_over_random=expected-selected, oracle_space=space,
        oracle_space_fraction=(expected-selected)/space if space > 1e-15 else None,
        random_assignment_interval95=np.percentile(random_errors, [2.5, 97.5]).tolist(),
        within_task_random_expected_rmse8=within_expected, within_task_oracle_rmse8=within_oracle,
        within_task_improvement_over_random=within_expected-selected,
        within_task_assignment_interval95=np.percentile(within_samples, [2.5, 97.5]).tolist(),
        random_repeats=repeats, interval_scope='Conditional random-allocation distribution, not a confidence interval',
        scope='Retrospective fixed-histogram diagnostics, including negative gains; not an online policy')


def policy_metrics(errors, prediction, choices, tasks, random_repeats=1000):
    gain = errors[:, 0] - errors[:, 1]
    chosen = errors[np.arange(len(errors)), choices]
    return dict(prediction=prediction_metrics(prediction, gain),
        actual_mean_calls=float(LOW + (HIGH-LOW) * choices.mean()),
        high_count=int(choices.sum()), states=len(errors), mean_rmse8=float(chosen.mean()),
        p95_state_rmse8=float(np.percentile(chosen, 95)), max_state_rmse8=float(chosen.max()),
        high_on_true_negative_gain_count=int(np.sum((choices == 1) & (gain < 0))),
        fixed_low_rmse8=float(errors[:, 0].mean()), fixed_high_rmse8=float(errors[:, 1].mean()),
        state_blind_target150_expected_rmse8=float(errors[:, 0].mean() - (TARGET-LOW)/(HIGH-LOW)*gain.mean()),
        same_histogram=same_histogram(errors, choices, tasks, random_repeats),
        per_task={str(t): dict(states=int(np.sum(tasks == t)),
            high_count=int(choices[tasks == t].sum()),
            mean_calls=float(LOW + (HIGH-LOW)*choices[tasks == t].mean()),
            mean_rmse8=float(chosen[tasks == t].mean()),
            signed_gain_mean=float(gain[tasks == t].mean())) for t in sorted(set(tasks.tolist()))})


def bootstrap_indices(rows, repeats=1000, seed=20261108):
    """Resample tasks, then whole episodes within each sampled task; preserve frames."""
    tasks = sorted({str(row['task_name']) for row in rows})
    by_task = {t: {} for t in tasks}
    for i, row in enumerate(rows):
        by_task[str(row['task_name'])].setdefault(str(row['episode_index']), []).append(i)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(repeats):
        parts = []
        for t in rng.choice(tasks, len(tasks), replace=True):
            episodes = sorted(by_task[t])
            for e in rng.choice(episodes, len(episodes), replace=True):
                parts.extend(by_task[t][e])
        samples.append(np.asarray(parts, dtype=np.int64))
    return samples


def allocation_advantage(errors, choices):
    gain = errors[:, 0] - errors[:, 1]
    return float(np.mean(gain * choices) - np.mean(gain) * np.mean(choices))


def paired_bootstrap(errors, choices, baseline, samples):
    def effects(ix):
        e, c, b = errors[ix], choices[ix], baseline[ix]
        return (float(np.mean(e[np.arange(len(ix)), c] - e[np.arange(len(ix)), b])),
                float((HIGH-LOW) * np.mean(c-b)), allocation_advantage(e, c),
                allocation_advantage(e, c) - allocation_advantage(e, b))
    point = effects(np.arange(len(errors)))
    values = np.asarray([effects(ix) for ix in samples])
    names = ('rmse8_minus_baseline', 'calls_minus_baseline', 'benefit_over_own_histogram_random',
             'allocation_benefit_minus_baseline')
    return dict(repeats=len(samples), resampling='task then whole episode; frames remain together',
        scope='Exposed development diagnostic; fitted predictions fixed, excludes training/refit uncertainty',
        cost_note='Direct RMSE contrasts are not necessarily cost-matched; report call differences and own-histogram benefits',
        effects={name: dict(estimate=point[i], interval95=np.percentile(values[:, i], [2.5, 97.5]).tolist())
                 for i, name in enumerate(names)})


def screen(data, rows, alphas=ALPHAS, resamples=1000):
    train, validation, groups = validate(data, rows)
    gain = finite(data['errors_rmse8'], 2)[:, 0] - finite(data['errors_rmse8'], 2)[:, 1]
    models, reports, predictions = {}, {}, {'train_indices': train, 'validation_indices': validation,
                                          'gain_true': gain}
    oof_choices, val_choices = {}, {}
    for method in METHODS:
        oof_prediction, oof_choice, folds = nested_oof(data, gain, groups, train, method, alphas)
        alpha, cv, _ = select_alpha(data, gain, groups, train, method, alphas)
        model = fit_candidates(data, gain, train, method, (alpha,))[alpha]
        val_prediction = predict(model, data, validation)
        calibration = calibrate_threshold(val_prediction)
        val_choice = (val_prediction > calibration['threshold']).astype(np.int64)
        models[method] = dict(model=model, train_task_cv=cv, calibration=calibration,
            calibration_scope='Validation predictions only; no validation gain/error used for threshold selection')
        reports[method] = dict(features=model['features'], final_alpha=alpha, outer_task_folds=folds,
            train_nested_task_oof=policy_metrics(np.asarray(data['errors_rmse8'])[train], oof_prediction,
                                                oof_choice, groups[train], resamples),
            validation_calibrated_development=policy_metrics(np.asarray(data['errors_rmse8'])[validation],
                                                val_prediction, val_choice, groups[validation], resamples))
        oof_choices[method], val_choices[method] = oof_choice, val_choice
        for name, value in [('train_oof_prediction', oof_prediction), ('train_oof_choice', oof_choice),
                            ('validation_prediction', val_prediction), ('validation_choice', val_choice)]:
            predictions[f'{method}_{name}'] = value
    for split, indices, choices in [('train_nested_task_oof', train, oof_choices),
                                    ('validation_calibrated_development', validation, val_choices)]:
        samples = bootstrap_indices([rows[i] for i in indices], resamples)
        for method in METHODS:
            reports[method][split]['group_bootstrap'] = paired_bootstrap(
                np.asarray(data['errors_rmse8'])[indices], choices[method], choices['baseline'], samples)
    fit = dict(schema_version=1, test_accessed=False, alpha_grid=list(alphas),
        candidate_names=['terminal97', 'global50'], candidate_calls=[LOW, HIGH], target_mean_calls=TARGET,
        label='signed RMSE8(terminal97,Full)-RMSE8(global50,Full), never clamped', methods=models,
        training_scope='Historical exposed train only; preprocessing and alpha training-task CV only',
        validation_scope='Historical exposed validation, cost-only threshold calibration, not independent confirmation')
    summary = dict(schema_version=1, test_accessed=False, predictor_fitted=True, dynamic_sr_measured=False,
        source_scope='Historical exposed development states; independent new-episode confirmation still required',
        primary_comparison='plus_interaction versus baseline', rows=len(rows), train_rows=len(train),
        validation_rows=len(validation), train_tasks=len(set(groups[train])), validation_tasks=len(set(groups[validation])),
        labels=dict(train_negative=int(np.sum(gain[train] < 0)), validation_negative=int(np.sum(gain[validation] < 0))),
        methods=reports, limitations=[
            'Validation threshold uses validation prediction distribution; reported validation policies are calibrated development diagnostics.',
            'Nested OOF withholds each task from fitting, preprocessing and threshold calibration; all historical tasks remain research-exposed.',
            'Raw labels use the newly collected common-prefix compiled backend; RMSE fidelity does not establish task success.',
            'Cost-only calibration is an upper operating point, not a deployment budget guarantee; ties/nonpositive predictions may leave budget unused.',
            'No compiled predictor latency or dynamic rollout success rate is measured by this CPU analysis.',
            'Bootstrap intervals condition on fitted predictions and do not include model-refit uncertainty.',
            'The world scalar is visible layer2 V magnitude, not a query-conditioned world-reading drift.'])
    return fit, summary, predictions


def report_zh(summary):
    lines = ['# 世界—动作计算价值：开发数据筛查', '',
        '仅使用历史已暴露的 train/validation；没有读取旧 test，没有动态闭环 SR。',
        '训练结果采用双层留一任务 OOF；validation 仅按预测分位校准成本阈值，其结果仍是开发诊断。', '',
        '| 范围 | 方法 | 实际平均调用 | 平均 RMSE8 | 对同直方图随机的改善 | gain Spearman |',
        '|---|---|---:|---:|---:|---:|']
    for scope in ('train_nested_task_oof', 'validation_calibrated_development'):
        for name in METHODS:
            r = summary['methods'][name][scope]
            corr = r['prediction']['spearman']
            corr_text = '未定义' if corr is None else f'{corr:.4f}'
            lines.append(f"| {scope} | {name} | {r['actual_mean_calls']:.3f} | {r['mean_rmse8']:.7f} | "
                         f"{r['same_histogram']['improvement_over_random']:.7f} | {corr_text} |")
    lines += ['', '改善为同候选直方图随机期望误差减去该方法误差，正值表示分配优于随机。',
        '不同方法实际调用可能不同；不能将未匹配成本的误差差值直接归因于信号。',
        '阈值只根据预测分位设置且不小于零，不用 validation 真实 gain 选阈值，也不为填满预算选择预测负收益状态。',
        '随机区间是条件分配分布；task→episode bootstrap 为固定预测下的开发诊断区间，未涵盖训练重拟合不确定性。',
        '各任务结果、gain预测指标、固定两档对照、随机与oracle以及分组区间详见 SUMMARY.json。',
        '下一阶段需冻结选择器，在新数据上确认信号增量并实测选择器时延，再进入动态闭环SR。']
    return '\n'.join(lines) + '\n'


def analyze_dataset(dataset_dir, output_dir):
    dataset_dir, output_dir = Path(dataset_dir), Path(output_dir)
    metadata_path, arrays_path = dataset_dir / 'DATASET.json', dataset_dir / 'DATASET.npz'
    metadata = json.loads(metadata_path.read_text())
    rows = metadata['rows']
    if any(row['split'] not in ('train', 'validation') for row in rows):
        raise ValueError('Refusing to open an archive containing test rows')
    expected = metadata.get('arrays_sha256')
    if expected is not None and sha(arrays_path) != expected:
        raise ValueError('Dataset array hash mismatch')
    with np.load(arrays_path, allow_pickle=False) as archive:
        data = {name: archive[name].copy() for name in WIDTHS}
    fit, summary, predictions = screen(data, rows)
    identity = dict(dataset_metadata_sha256=sha(metadata_path), dataset_arrays_sha256=sha(arrays_path),
                    analysis_source_sha256=sha(__file__))
    fit.update(identity)
    summary.update(identity)
    assert not (output_dir / 'COMPLETE.json').exists(), 'Completed fitted artifacts are immutable'
    output_dir.mkdir(parents=True, exist_ok=True)
    dump(output_dir / 'FIT.json', fit)
    dump(output_dir / 'SUMMARY.json', summary)
    (output_dir / 'REPORT_ZH.md').write_text(report_zh(summary))
    np.savez_compressed(output_dir / 'PREDICTIONS.npz', **predictions)
    dump(output_dir / 'FIT_COMPLETE.json', dict(schema_version=1, test_accessed=False, **identity,
        files={'FIT.json': sha(output_dir / 'FIT.json')}))
    dump(output_dir / 'COMPLETE.json', dict(test_accessed=False, **identity,
        files={name: sha(output_dir / name) for name in ('FIT.json', 'SUMMARY.json', 'REPORT_ZH.md',
                                                       'PREDICTIONS.npz', 'FIT_COMPLETE.json')}))
    print('ANALYSIS_COMPLETE', output_dir, flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-dir', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    analyze_dataset(args.dataset_dir, args.output)
