"""CPU-only initial-world budget classifier with scene-held-out evaluation.

The classifier learns low97 sufficiency versus observed first-plan rescue.
All required feature files must be complete before fitting. Outcome fields are
labels/diagnostics only. They never enter a feature matrix.
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '8')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
os.environ.setdefault('MKL_NUM_THREADS', '8')

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
FAMILIES = ('task_only', 'proprio_only', 'world_only', 'world_proprio')
LAMBDA = 1.0
THRESHOLD = .5
PCA_COMPONENTS = 8
EPS = 1e-12


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def atomic_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def write(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def save_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def protocol():
    return dict(
        families=list(FAMILIES), model='L2 logistic regression; unpenalized intercept',
        lambda_l2=LAMBDA, threshold=THRESHOLD, pca_components=PCA_COMPONENTS,
        objective='sum class-balanced logistic loss + lambda/2 * coefficient squared norm',
        class_weights='Each training class has n_train/2 total weight',
        world_preprocessing='Each of nine native V layer/camera vectors is independently L2-normalized per sample; flatten; training-only channel standardization; centered Gram PCA; training-only PC standardization',
        proprio_preprocessing='Training-only channel mean/std; zero-variance training channels removed',
        pca_dimension='min(8,n_train-1,numerical_rank); no test rows in mean/std/PCA',
        task_encoding='Training-task vocabulary only; unseen task maps to an all-zero vector',
        primary_validation='Leave one complete canonical scene out; one initial observation per scene',
        sanity_validation='Leave one task out', no_tuning=True, no_gpu=True,
        labels='0: known all97 success; 1: all97 failure rescued by first165 then97',
        excluded_labels='Both-fail and not-yet-tested scenes receive predictions but do not become negative labels',
        selection='Compare all fixed families; do not pick a winner or threshold using reported outcomes',
        scope='Exploratory development-cohort classification; no inferred policy SR or deployed rule',
    )


def load_dataset(root):
    root = Path(root)
    declared = read(root / 'CASES.json')
    rows = declared['rows']
    if not rows:
        raise ValueError('No declared initial scenes')
    if len({r['state_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate state_id')
    if len({r['scene_key'] for r in rows}) != len(rows):
        raise ValueError('Duplicate canonical scene')
    for r in rows:
        label = r.get('label')
        if label is not None and (type(label) is not int or label not in (0, 1)):
            raise ValueError(('Invalid binary label', r['state_id'], label))
    missing, arrays, receipts = [], [], {}
    for r in rows:
        folder = root / 'features' / r['state_id']
        features = folder / 'FEATURES.npz'
        complete = folder / 'COMPLETE.json'
        if not features.is_file() or not complete.is_file():
            missing.append(dict(state_id=r['state_id'], task=r['task'], scene_key=r['scene_key']))
            continue
        receipt = read(complete)
        if receipt.get('state_id') != r['state_id'] or receipt.get('scene_key') != r['scene_key']:
            raise ValueError(('Feature receipt belongs to another scene', str(complete)))
        if sha(features) != receipt['features_sha256']:
            raise ValueError(('Feature checksum mismatch', str(features)))
        if receipt.get('cases_sha256') is not None and receipt['cases_sha256'] != sha(root / 'CASES.json'):
            raise ValueError(('Feature cohort mismatch', str(complete)))
        if receipt.get('zero_action_blocks') is not True:
            raise ValueError(('Features must precede action denoising', str(complete)))
        metadata = folder / 'METADATA.json'
        if 'metadata_sha256' in receipt:
            if not metadata.is_file() or sha(metadata) != receipt['metadata_sha256']:
                raise ValueError(('Feature metadata checksum mismatch', str(metadata)))
            receipts[str(metadata)] = receipt['metadata_sha256']
        with np.load(features, allow_pickle=False) as data:
            world = np.asarray(data['world'], dtype=np.float64)
            proprio = np.asarray(data['proprio'], dtype=np.float64).reshape(-1)
        if world.shape != (3, 3, 3072) or proprio.shape != (14,):
            raise ValueError(('Unexpected world/proprio shape', r['state_id'], world.shape, proprio.shape))
        if not np.isfinite(world).all() or not np.isfinite(proprio).all():
            raise ValueError(('Nonfinite input feature', r['state_id']))
        arrays.append((world, proprio))
        receipts[str(features)] = receipt['features_sha256']
        receipts[str(complete)] = sha(complete)
    if missing:
        return dict(status='incomplete', declared_scenes=len(rows), available_scenes=len(rows)-len(missing),
                    missing=missing, training_started=False,
                    reason='Do not silently fit a smaller completed subset')
    assert len(arrays) == len(rows)
    labels = np.array([-1 if r.get('label') is None else r['label'] for r in rows], dtype=np.int64)
    if (labels == 0).sum() < 2 or (labels == 1).sum() < 2:
        raise ValueError('Scene-held-out fitting needs at least two scenes in each supervised class')
    return dict(status='ready', rows=rows, labels=labels,
                world=np.stack([x[0] for x in arrays]), proprio=np.stack([x[1] for x in arrays]),
                receipts=receipts, cases_sha256=sha(root / 'CASES.json'))


def normalize_world(world):
    world = np.asarray(world, dtype=np.float64)
    if world.ndim != 4 or world.shape[1:3] != (3, 3):
        raise ValueError('Expected samples x three layers x three cameras x channels')
    norms = np.linalg.norm(world, axis=-1, keepdims=True)
    if np.any(norms <= EPS):
        raise ValueError('Degenerate native world vector')
    return (world / norms).reshape(len(world), -1)


def fit_scaler(train):
    train = np.asarray(train, dtype=np.float64)
    mean = train.mean(0)
    std = train.std(0)
    active = std > EPS
    safe_std = np.where(active, std, 1.)
    return dict(mean=mean, std=safe_std, active=active)


def transform_scaler(values, state):
    return ((np.asarray(values) - state['mean']) / state['std'])[:, state['active']]


def fit_pca(train, n_components=PCA_COMPONENTS):
    """Train-only standardization and PCA from the n-by-n Gram matrix."""
    scale = fit_scaler(train)
    z = transform_scaler(train, scale)
    if z.shape[1] == 0:
        return dict(scaler=scale, components=np.empty((0, 0)), singular_values=np.empty(0),
                    pc_scaler=fit_scaler(np.empty((len(train), 0))), explained_fraction=[])
    gram = z @ z.T
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    cutoff = max(EPS, float(eigenvalues[0]) * 1e-10)
    rank = int((eigenvalues > cutoff).sum())
    count = min(n_components, len(train)-1, rank)
    eigenvalues = eigenvalues[:count]
    eigenvectors = eigenvectors[:, :count]
    singular = np.sqrt(eigenvalues)
    components = (eigenvectors.T @ z) / singular[:, None]
    # Deterministic signs make persisted parameters reproducible.
    if count:
        maxima = np.argmax(np.abs(components), axis=1)
        signs = np.sign(components[np.arange(count), maxima])
        components *= np.where(signs == 0, 1., signs)[:, None]
    scores = z @ components.T
    return dict(scaler=scale, components=components, singular_values=singular,
                pc_scaler=fit_scaler(scores),
                explained_fraction=(eigenvalues / max(EPS, float(np.trace(gram)))).tolist())


def transform_pca(values, state):
    z = transform_scaler(values, state['scaler'])
    return transform_scaler(z @ state['components'].T, state['pc_scaler'])


def fit_logistic(train_x, train_y):
    train_y = np.asarray(train_y, dtype=np.int64)
    x = np.asarray(train_x, dtype=np.float64)
    if len(np.unique(train_y)) != 2:
        return dict(single_class=True, prior=float(train_y.mean()), coef=np.zeros(x.shape[1]), intercept=0.,
                    converged=True, iterations=0, gradient_max_abs=0.)
    weights = np.array([len(train_y) / (2 * np.count_nonzero(train_y == y)) for y in train_y])
    design = np.column_stack((np.ones(len(x)), x))

    def objective(theta):
        logits = design @ theta
        loss = np.sum(weights * (np.logaddexp(0., logits) - train_y * logits))
        loss += .5 * LAMBDA * np.sum(theta[1:]**2)
        gradient = design.T @ (weights * (expit(logits) - train_y))
        gradient[1:] += LAMBDA * theta[1:]
        return float(loss), gradient

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B',
                      options=dict(maxiter=2000, ftol=1e-12, gtol=1e-8))
    if not result.success:
        raise RuntimeError(('Logistic optimization did not converge', result.message))
    return dict(single_class=False, coef=result.x[1:], intercept=float(result.x[0]),
                converged=True, iterations=int(result.nit),
                gradient_max_abs=float(np.abs(objective(result.x)[1]).max()))


def predict_logistic(values, state):
    if state['single_class']:
        return np.full(len(values), state['prior'])
    return expit(np.asarray(values) @ state['coef'] + state['intercept'])


def one_hot(tasks, vocabulary):
    return np.asarray([[float(task == word) for word in vocabulary] for task in tasks], dtype=np.float64)


def fit_transforms(world_train, proprio_train, tasks_train):
    return dict(world=fit_pca(world_train), proprio=fit_scaler(proprio_train),
                task_vocabulary=sorted(set(tasks_train)))


def transform_families(world, proprio, tasks, state):
    w = transform_pca(world, state['world'])
    p = transform_scaler(proprio, state['proprio'])
    return dict(task_only=one_hot(tasks, state['task_vocabulary']),
                proprio_only=p, world_only=w, world_proprio=np.column_stack((w, p)))


def known_high_success(row):
    for key in ('first_upgrade_success', 'high_success', 'p1_success'):
        value = row.get(key)
        if value is not None:
            if type(value) is not bool:
                raise ValueError(('Invalid high-budget outcome', row['state_id'], key))
            return value
    return None


def metrics(y, scores):
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores)
    selected = scores >= THRESHOLD
    pos, neg = scores[y == 1], scores[y == 0]
    auc = float(np.mean((pos[:, None] > neg) + .5 * (pos[:, None] == neg)))
    ap = 0.
    seen = seen_positive = 0
    for value in sorted(set(scores), reverse=True):
        group = scores == value
        group_positive = int(y[group].sum())
        seen += int(group.sum())
        seen_positive += group_positive
        ap += group_positive / len(pos) * seen_positive / seen
    true_positive = int(np.sum(selected & (y == 1)))
    false_positive = int(np.sum(selected & (y == 0)))
    return dict(samples=len(y), rescue_total=len(pos), rescue_selected=true_positive,
                rescue_missed=len(pos)-true_positive, low97_sufficient_total=len(neg),
                low97_sufficient_selected_for_upgrade=false_positive,
                upgrade_total=int(selected.sum()), rescue_recall=true_positive/len(pos),
                precision=true_positive/(true_positive+false_positive) if true_positive+false_positive else None,
                roc_auc=auc, average_precision=float(ap), threshold=THRESHOLD,
                false_positive_meaning='Unnecessary upgrade; harm requires the corresponding upgrade rollout outcome')


def cross_validate(dataset, group_key, progress_path):
    labelled = np.flatnonzero(dataset['labels'] >= 0)
    rows = [dataset['rows'][i] for i in labelled]
    world = normalize_world(dataset['world'][labelled])
    proprio = dataset['proprio'][labelled]
    y = dataset['labels'][labelled]
    tasks = np.array([r['task'] for r in rows])
    groups = np.array([r[group_key] for r in rows])
    scores = {name: np.full(len(rows), np.nan) for name in FAMILIES}
    folds = []
    started = time.monotonic()
    unique = sorted(set(groups))
    for fold_index, group in enumerate(unique):
        test = groups == group
        train = ~test
        if not set(groups[train]).isdisjoint(set(groups[test])):
            raise AssertionError('Train/test scene overlap')
        transform = fit_transforms(world[train], proprio[train], tasks[train])
        train_x = transform_families(world[train], proprio[train], tasks[train], transform)
        test_x = transform_families(world[test], proprio[test], tasks[test], transform)
        summary = dict(heldout=str(group), train_scenes=int(train.sum()), test_scenes=int(test.sum()),
                       train_positive=int(y[train].sum()), test_positive=int(y[test].sum()),
                       pca_components=int(transform['world']['components'].shape[0]),
                       train_scene_keys=[r['scene_key'] for r, yes in zip(rows, train) if yes],
                       test_scene_keys=[r['scene_key'] for r, yes in zip(rows, test) if yes], models={})
        for name in FAMILIES:
            model = fit_logistic(train_x[name], y[train])
            scores[name][test] = predict_logistic(test_x[name], model)
            summary['models'][name] = {key: model[key] for key in (
                'single_class', 'converged', 'iterations', 'gradient_max_abs')}
        folds.append(summary)
        write(progress_path, dict(phase=group_key, completed_folds=fold_index+1, total_folds=len(unique),
                                  heldout=str(group), elapsed_s=round(time.monotonic()-started)))
        if (fold_index+1) % 10 == 0 or fold_index+1 == len(unique):
            print('CLASSIFIER_FOLD', group_key, fold_index+1, '/', len(unique), flush=True)
    predictions, results = [], {}
    for name in FAMILIES:
        if not np.isfinite(scores[name]).all():
            raise AssertionError('Missing out-of-fold prediction')
        results[name] = metrics(y, scores[name])
        selected = scores[name] >= THRESHOLD
        negative_high = [(r, bool(chosen)) for r, chosen in zip(rows, selected) if r['label'] == 0]
        results[name].update(
            selected_low97_success_with_known_upgrade_outcome=sum(chosen and known_high_success(r) is not None for r, chosen in negative_high),
            selected_low97_success_with_known_harm=sum(chosen and known_high_success(r) is False for r, chosen in negative_high),
            selected_low97_success_requiring_rollout=sum(chosen and known_high_success(r) is None for r, chosen in negative_high))
        for row, score in zip(rows, scores[name]):
            predictions.append(dict(validation=group_key, family=name, state_id=row['state_id'],
                scene_key=row['scene_key'], task=row['task'], cohort=row.get('cohort'), label=row['label'],
                score=float(score), upgrade=bool(score >= THRESHOLD),
                first_upgrade_success=known_high_success(row)))
    return dict(metrics=results, folds=folds), predictions


def scaler_arrays(prefix, state):
    return {prefix+'_mean': state['mean'], prefix+'_std': state['std'], prefix+'_active': state['active']}


def predict_saved_model(parameter_path, world, proprio, tasks, family):
    """Apply a frozen full-fit model to initial features, without outcome inputs."""
    if family not in FAMILIES:
        raise ValueError(('Unknown fixed classifier family', family))
    with np.load(parameter_path, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    def scaler(prefix):
        return dict(mean=arrays[prefix+'_mean'], std=arrays[prefix+'_std'], active=arrays[prefix+'_active'])
    state = dict(world=dict(scaler=scaler('world_input'), components=arrays['world_components'],
                            pc_scaler=scaler('world_pc')),
                 proprio=scaler('proprio'), task_vocabulary=arrays['task_vocabulary'].tolist())
    values = transform_families(normalize_world(world), np.asarray(proprio), np.asarray(tasks), state)
    return expit(values[family] @ arrays[family+'_coef'] + float(arrays[family+'_intercept']))


def fit_all(dataset, output):
    known = dataset['labels'] >= 0
    world = normalize_world(dataset['world'])
    proprio = dataset['proprio']
    tasks = np.array([r['task'] for r in dataset['rows']])
    transform = fit_transforms(world[known], proprio[known], tasks[known])
    values = transform_families(world, proprio, tasks, transform)
    arrays = dict(world_components=transform['world']['components'],
                  world_singular_values=transform['world']['singular_values'],
                  task_vocabulary=np.array(transform['task_vocabulary'], dtype=str))
    arrays.update(scaler_arrays('world_input', transform['world']['scaler']))
    arrays.update(scaler_arrays('world_pc', transform['world']['pc_scaler']))
    arrays.update(scaler_arrays('proprio', transform['proprio']))
    predictions, model_metadata = [], {}
    for name in FAMILIES:
        model = fit_logistic(values[name][known], dataset['labels'][known])
        arrays[name+'_coef'] = model['coef']
        arrays[name+'_intercept'] = np.array(model['intercept'])
        scores = predict_logistic(values[name], model)
        model_metadata[name] = dict(converged=model['converged'], iterations=model['iterations'],
                                    input_dimensions=values[name].shape[1], threshold=THRESHOLD)
        for row, score in zip(dataset['rows'], scores):
            predictions.append(dict(family=name, state_id=row['state_id'], scene_key=row['scene_key'],
                task=row['task'], label=row.get('label'), label_category=row.get('label_category'),
                cohort=row.get('cohort'), score=float(score), upgrade=bool(score >= THRESHOLD),
                fit_membership='training' if row.get('label') is not None else 'excluded_label_diagnostic',
                interpretation='Training predictions are not validation; excluded cases have no binary training label',
                first_upgrade_success=known_high_success(row)))
    model_path = output / 'MODEL_PARAMETERS.npz'
    save_npz(model_path, arrays)
    write(output / 'MODELS.json', dict(families=model_metadata, parameter_path=str(model_path),
        parameter_sha256=sha(model_path), world_shape=[3, 3, 3072], proprio_shape=[14],
        pooling='Native video V at layers9/19/29, camerashead/left/right',
        preprocessing=protocol(), training_scene_keys=[r['scene_key'] for r in dataset['rows'] if r.get('label') is not None],
        task_vocabulary=transform['task_vocabulary'], automatic_deployment=False,
        no_model_selected_as_winner=True))
    return predictions


def save_csv(path, rows):
    if not rows:
        atomic_text(path, '')
        return
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, buffer.getvalue())


def main(root=ROOT, output=None, check_only=False):
    root = Path(root).resolve()
    output = Path(output).resolve() if output else root / 'classification'
    dataset = load_dataset(root)
    if dataset['status'] == 'incomplete':
        write(root / 'jobs/CLASSIFIER_INCOMPLETE.json', dataset)
        print('CLASSIFIER_INCOMPLETE', dataset['available_scenes'], '/', dataset['declared_scenes'], flush=True)
        return dataset
    if check_only:
        result = dict(status='ready', scenes=len(dataset['rows']),
                      positive=int((dataset['labels'] == 1).sum()), negative=int((dataset['labels'] == 0).sum()),
                      excluded=int((dataset['labels'] < 0).sum()), training_started=False)
        print(json.dumps(result), flush=True)
        return result
    identity = dict(cases_sha256=dataset['cases_sha256'], feature_receipts=dataset['receipts'],
                    fit_script_sha256=sha(Path(__file__)), protocol=protocol())
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    completion = output / 'COMPLETE.json'
    if completion.exists():
        previous = read(completion)
        if previous['input_fingerprint'] != fingerprint:
            raise RuntimeError('Completed analysis has a different dataset/protocol; use a new output directory')
        for path, digest in previous['artifacts'].items():
            if sha(path) != digest:
                raise ValueError(('Completed analysis changed', path))
        print('CLASSIFIER_ALREADY_COMPLETE', output, flush=True)
        return read(output / 'RESULTS.json')
    output.mkdir(parents=True, exist_ok=True)
    write(output / 'FIT_PROTOCOL.json', protocol())
    write(output / 'INPUT_IDENTITY.json', identity)
    write(output / 'DATASET.json', dict(rows=dataset['rows'], cases_sha256=dataset['cases_sha256'],
        primary_samples=int((dataset['labels'] >= 0).sum()), positive=int((dataset['labels'] == 1).sum()),
        negative=int((dataset['labels'] == 0).sum()), excluded=int((dataset['labels'] < 0).sum()),
        source_feature_receipts=dataset['receipts'], primary_labels_ignore_later_both_fail_outcomes=True))
    started = time.monotonic()
    scene_result, scene_predictions = cross_validate(dataset, 'scene_key', root / 'jobs/CLASSIFIER_PROGRESS.json')
    task_result, task_predictions = cross_validate(dataset, 'task', root / 'jobs/CLASSIFIER_PROGRESS.json')
    save_csv(output / 'OOF_PREDICTIONS.csv', scene_predictions + task_predictions)
    fitted_predictions = fit_all(dataset, output)
    save_csv(output / 'FITTED_AND_DIAGNOSTIC_PREDICTIONS.csv', fitted_predictions)
    validation_candidates = [dict(state_id=r['state_id'], scene_key=r['scene_key'], task=r['task'],
        family=r['family'], oof_score=r['score'], decision='upgrade_first_plan',
        reason='Original97 success selected high by scene-held-out model; corresponding upgrade outcome unknown')
        for r in scene_predictions if r['label'] == 0 and r['upgrade'] and r['first_upgrade_success'] is None]
    write(output / 'VALIDATION_CANDIDATES.json', dict(rows=validation_candidates,
        unique_scenes=len({r['scene_key'] for r in validation_candidates}), automatic_execution=False,
        interpretation='Candidates only; no new rollout or outcome is claimed. OOF decisions are not full-fit in-sample decisions.'))
    result = dict(status='complete', total_feature_scenes=len(dataset['rows']),
        primary_samples=int((dataset['labels'] >= 0).sum()), positive=int((dataset['labels'] == 1).sum()),
        negative=int((dataset['labels'] == 0).sum()), excluded=int((dataset['labels'] < 0).sum()),
        scene_held_out=scene_result, task_held_out=task_result, protocol=protocol(),
        wall_seconds=time.monotonic()-started, input_fingerprint=fingerprint,
        new_gpu_inferences=0, new_rollouts=0, measured_policy_sr=None,
        limitations=['Outcome-selected development labels; OOF is exploratory, not new-scene validation',
                     'False upgrade among97 successes is not necessarily harm; actual high outcome must be measured',
                     'Only original-sufficient versus first-upgrade-rescuable scenes enter binary training',
                     'Few positive scenes; no threshold/model tuning or claim of significant superiority'])
    write(output / 'RESULTS.json', result)
    lines = ['# 初始世界表征：首次plan预算分类', '',
        f"特征齐全：{len(dataset['rows'])}个初始场景。主训练标签{result['negative']}个97已足够、{result['positive']}个首次升级救回；另{result['excluded']}个两档失败／未知场景仅作诊断预测。", '',
        '只读取首次观察的原生视频V与机器人状态。每个初始场景仅一行，当前完整165动作、后续轨迹和结局不进入特征。', '',
        '固定四个模型、L2 λ=1、阈值0.5。世界向量按层／相机独立L2归一，标准化和至多8维PCA均只拟合训练场景；PCA使用训练样本Gram矩阵。没有按结果调阈值或选择最佳模型。', '',
        '|验证|特征|抓到救回|误升原成功|升级总数|AUC|AP|', '|---|---|---:|---:|---:|---:|---:|']
    for label, evaluated in [('留初始场景', scene_result), ('留任务', task_result)]:
        for family in FAMILIES:
            m = evaluated['metrics'][family]
            lines.append(f"|{label}|{family}|{m['rescue_selected']}/{m['rescue_total']}|{m['low97_sufficient_selected_for_upgrade']}/{m['low97_sufficient_total']}|{m['upgrade_total']}/{m['samples']}|{m['roc_auc']:.3f}|{m['average_precision']:.3f}|")
    lines += ['', '误升原成功表示97本来已足够却被选为升级，不等于已经测得升级造成失败。已知高预算结局与待测结局在机器结果中分开，不能据此推算完整SR。',
        '训练标签与特征来自已有开发场景，少数救回正例限制结论。留任务结果用于检查任务相关性，所有固定模型均报告。', '',
        '已保存各模型的完整训练参数，但没有自动部署或启动新rollout。后续只需优先验证被留出分类器选中升级、且高预算结局未知的原成功场景。', '',
        '[逐例留出预测](OOF_PREDICTIONS.csv) · [完整结果](RESULTS.json) · [待验证候选](VALIDATION_CANDIDATES.json) · [模型参数说明](MODELS.json)', '']
    atomic_text(output / 'REPORT_ZH.md', '\n'.join(lines))
    artifacts = {str(p): sha(p) for p in output.iterdir() if p.is_file() and p.name != 'COMPLETE.json'}
    receipt = dict(status='complete', input_fingerprint=fingerprint, artifacts=artifacts, no_gpu=True, no_new_rollouts=True)
    write(completion, receipt)
    write(root / 'jobs/CLASSIFIER_COMPLETE.json', dict(status='complete', result_path=str(output / 'RESULTS.json'),
        result_sha256=sha(output / 'RESULTS.json'), complete_path=str(completion), complete_sha256=sha(completion)))
    print('CLASSIFIER_COMPLETE', result['primary_samples'], 'samples', output, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-only', action='store_true')
    arguments = parser.parse_args()
    try:
        main(arguments.root, arguments.output, arguments.check_only)
    except BaseException as error:
        import traceback
        write(arguments.root / 'jobs/CLASSIFIER_FAILURE.json', dict(error=repr(error), traceback=traceback.format_exc()))
        raise
