"""Small fixed classifiers with task/scene-held-out development predictions.

All scaling and PCA are fitted within the training fold. These labels have
already informed earlier signal exploration: cross-validation here does not
turn this development set into an independent evaluation or a rollout SR test.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


ROOT = Path(__file__).resolve().parent
LAMBDA = 1.0
MAX_COMPONENTS = 3
VAR_EPS = 1e-12
MODELS = ('linear_logistic', 'quadratic_logistic')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scene_weights(groups):
    groups = np.asarray(groups)
    weight = np.array([1. / np.count_nonzero(groups == g) for g in groups])
    return weight / weight.sum()


def train_weights(y, groups):
    """Equalize scene mass first, then balance total class mass.

The second operation can change individual scene totals when labels vary
within a scene; this is not a simultaneous solution to both constraints.
    """
    w = scene_weights(groups)
    if np.unique(y).size == 2:
        for label in (0, 1):
            selected = y == label
            w[selected] *= .5 / w[selected].sum()
    return w / w.sum()


def metric(y, score, weight=None):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    w = np.ones(y.size, dtype=float) if weight is None else np.asarray(weight, dtype=float)
    if y.ndim != 1 or score.shape != y.shape or w.shape != y.shape:
        raise ValueError('Metric vectors must agree')
    if not np.isfinite(score).all() or (w < 0).any() or not w.sum() > 0:
        raise ValueError('Invalid scores or weights')
    w = w / w.sum()
    positive = float(w[y == 1].sum())
    negative = float(w[y == 0].sum())
    # Pairwise weighted AUC treats tied scores as half a concordant pair.
    if positive > 0 and negative > 0:
        p = score[y == 1][:, None]
        n = score[y == 0][None, :]
        pair = w[y == 1][:, None] * w[y == 0][None, :]
        auc = float(np.sum(pair * ((p > n) + .5 * (p == n))) / (positive * negative))
    else:
        auc = None
    # AP groups equal scores before computing a step in recall; tie order
    # therefore cannot create an artificial ranking advantage.
    ap = None
    if positive > 0:
        cumulative_all = cumulative_pos = ap_value = 0.
        for value in np.unique(score)[::-1]:
            selected = score == value
            new_pos = float(w[selected & (y == 1)].sum())
            cumulative_all += float(w[selected].sum())
            cumulative_pos += new_pos
            ap_value += (new_pos / positive) * (cumulative_pos / cumulative_all)
        ap = float(ap_value)
    predicted = score >= .5
    clipped = np.clip(score, 1e-12, 1 - 1e-12)
    return dict(roc_auc=auc, average_precision=ap, positive_prevalence=positive,
                brier=float(np.sum(w * (score-y)**2)),
                log_loss=float(-np.sum(w * (y*np.log(clipped)+(1-y)*np.log1p(-clipped)))),
                weighted_precision=float(w[predicted & (y == 1)].sum()/w[predicted].sum())
                    if predicted.any() else None,
                weighted_recall=float(w[predicted & (y == 1)].sum()/positive) if positive > 0 else None)


def summarize(rows, score):
    y = np.array([r['delta_sr'] > 0 for r in rows], dtype=int)
    groups = np.array([r['group'] for r in rows])
    signed = np.array([r['delta_sr'] for r in rows])
    predicted = np.asarray(score) >= .5
    return dict(states=len(rows), scenes=int(np.unique(groups).size),
                state_weighted=metric(y, score),
                scene_equal=metric(y, score, scene_weights(groups)),
                threshold=.5, threshold_operator='>=',
                upgrade_count=int(predicted.sum()),
                rescue_total=int((signed == 1).sum()), rescue_tp=int((predicted & (signed == 1)).sum()),
                harm_total=int((signed == -1).sum()), harm_fp=int((predicted & (signed == -1)).sum()),
                tie_total=int((signed == 0).sum()), tie_fp=int((predicted & (signed == 0)).sum()))


def reduce_features(x_train, x_test):
    """Train-only z-score, train-only PCA at most three axes, then z-score."""
    mean = x_train.mean(0)
    std = x_train.std(0)
    active = std > VAR_EPS
    if not active.any():
        return np.zeros((len(x_train), 0)), np.zeros((len(x_test), 0)), dict(
            input_dimensions=x_train.shape[1], active_dimensions=0, dimensions=0,
            pca_used=False, explained_variance_ratio=[], fit_scope='training rows only')
    train = (x_train[:, active] - mean[active]) / std[active]
    test = (x_test[:, active] - mean[active]) / std[active]
    pca_used = train.shape[1] > MAX_COMPONENTS
    variance_ratio = []
    if pca_used:
        _, singular, vt = np.linalg.svd(train, full_matrices=False)
        dimensions = min(MAX_COMPONENTS, train.shape[0]-1, train.shape[1])
        rank = int(np.count_nonzero(singular > VAR_EPS))
        dimensions = min(dimensions, rank)
        components = vt[:dimensions]
        train = train @ components.T
        test = test @ components.T
        variance_ratio = (singular[:dimensions]**2 / np.sum(singular**2)).tolist()
    # Equalize retained coordinates without whitening from test information.
    reduced_mean = train.mean(0)
    reduced_std = train.std(0)
    retained = reduced_std > VAR_EPS
    train = (train[:, retained]-reduced_mean[retained])/reduced_std[retained]
    test = (test[:, retained]-reduced_mean[retained])/reduced_std[retained]
    info = dict(input_dimensions=int(x_train.shape[1]), active_dimensions=int(active.sum()),
                dimensions=int(train.shape[1]), pca_used=pca_used,
                explained_variance_ratio=variance_ratio, fit_scope='training rows only')
    return train, test, info


def quadratic_features(train, test):
    def expand(x):
        terms = [x, x*x]
        terms += [x[:, i:i+1]*x[:, j:j+1] for i in range(x.shape[1]) for j in range(i+1, x.shape[1])]
        return np.concatenate(terms, axis=1)
    if train.shape[1] == 0:
        return train, test
    a, b = expand(train), expand(test)
    mean, std = a.mean(0), a.std(0)
    valid = std > VAR_EPS
    return (a[:, valid]-mean[valid])/std[valid], (b[:, valid]-mean[valid])/std[valid]


def preprocess_features(x_train, x_test, nuisance_columns):
    """Retain nuisance covariates; PCA is restricted to signal columns."""
    nuisance = np.asarray(nuisance_columns, dtype=int)
    if nuisance.size != np.unique(nuisance).size or (nuisance < 0).any() or (nuisance >= x_train.shape[1]).any():
        raise ValueError('Invalid nuisance column specification')
    signal = np.array([i for i in range(x_train.shape[1]) if i not in nuisance], dtype=int)
    if nuisance.size:
        mean=x_train[:,nuisance].mean(0);std=x_train[:,nuisance].std(0)
        active=std > VAR_EPS
        control_train=(x_train[:,nuisance][:,active]-mean[active])/std[active]
        control_test=(x_test[:,nuisance][:,active]-mean[active])/std[active]
    else:
        active=np.zeros(0,dtype=bool)
        control_train=np.zeros((len(x_train),0));control_test=np.zeros((len(x_test),0))
    train,test,info=reduce_features(x_train[:,signal],x_test[:,signal])
    train=np.column_stack((control_train,train));test=np.column_stack((control_test,test))
    return train,test,dict(total_input_dimensions=int(x_train.shape[1]),
        specified_nuisance_columns=nuisance.tolist(),active_nuisance_dimensions=int(active.sum()),
        signal_reduction=info,total_output_dimensions=int(train.shape[1]))


def fit_predict(train, test, y, groups):
    weight = train_weights(y, groups)
    if np.unique(y).size < 2:
        probability = float(y[0])
        return np.full(len(test), probability), dict(fallback='single training class', probability=probability)
    design = np.column_stack((np.ones(len(train)), train))
    evaluation = np.column_stack((np.ones(len(test)), test))

    def objective(beta):
        eta = design @ beta
        loss = np.sum(weight * (np.logaddexp(0., eta) - y*eta)) + .5*LAMBDA*np.dot(beta[1:], beta[1:])
        gradient = design.T @ (weight*(expit(eta)-y))
        gradient[1:] += LAMBDA*beta[1:]
        return float(loss), gradient

    result = minimize(objective, np.zeros(design.shape[1]), method='L-BFGS-B', jac=True,
                      options=dict(maxiter=1000, ftol=1e-13, gtol=1e-9, maxls=50))
    gradient_inf = float(np.max(np.abs(objective(result.x)[1])))
    if not result.success and gradient_inf > 1e-6:
        raise RuntimeError(('Logistic fit failed', result.message, gradient_inf))
    score = expit(evaluation @ result.x)
    return score, dict(success=bool(result.success), iterations=int(result.nit),
                       gradient_inf=gradient_inf, objective=float(result.fun),
                       coefficients=result.x.tolist(), training_positive_mass=float(weight[y == 1].sum()),
                       training_scene_mass={str(g):float(weight[groups == g].sum()) for g in np.unique(groups)})


def cross_validate(rows, x, nuisance_columns=(), linear_only=False):
    y = np.array([r['delta_sr'] > 0 for r in rows], dtype=int)
    groups = np.array([r['group'] for r in rows])
    model_names = MODELS[:1] if linear_only else MODELS
    scores = {name:np.full(len(rows), np.nan) for name in (*model_names, 'scene_prevalence_intercept', 'balanced_intercept', 'never_upgrade')}
    folds = []
    for group in np.unique(groups):
        test_index = np.where(groups == group)[0]
        train_index = np.where(groups != group)[0]
        assert not set(groups[test_index]) & set(groups[train_index])
        train, test, reduction = preprocess_features(x[train_index], x[test_index], nuisance_columns)
        prior = float(np.sum(scene_weights(groups[train_index])*y[train_index]))
        scores['scene_prevalence_intercept'][test_index] = prior
        scores['balanced_intercept'][test_index] = .5 if np.unique(y[train_index]).size == 2 else float(y[train_index][0])
        scores['never_upgrade'][test_index] = 0.
        fitting = {}
        for model in model_names:
            if model == 'quadratic_logistic' and train.shape[1] > 6:
                raise ValueError('Fixed quadratic model is restricted to at most six input coordinates')
            a, b = (train, test) if model == 'linear_logistic' else quadratic_features(train, test)
            pred, info = fit_predict(a, b, y[train_index], groups[train_index])
            scores[model][test_index] = pred
            fitting[model] = dict(dimensions=int(a.shape[1]), **info)
        folds.append(dict(held_out_scene=str(group), train_states=int(len(train_index)), test_states=int(len(test_index)),
                          train_rescues=int(y[train_index].sum()), test_rescues=int(y[test_index].sum()),
                          test_state_ids=[rows[i]['state_id'] for i in test_index],
                          reduction=reduction, fitting=fitting))
    if any(not np.isfinite(value).all() for value in scores.values()):
        raise AssertionError('Each state needs exactly one held-out prediction')
    models = []
    for name, values in scores.items():
        slices = {}
        for slice_name, selected in [('first_plan',np.array([r['index'] == 0 for r in rows])),
                                     ('has_history',np.array([r['history_available'] for r in rows]))]:
            if selected.any():
                slices[slice_name] = summarize([r for r, take in zip(rows, selected) if take], values[selected])
        predictions = [dict(**{k:row[k] for k in ('state_id','task','scene','group','index','delta_sr')},
                            rescue_label=int(row['delta_sr'] > 0), oof_probability=float(value),
                            recommend_upgrade=bool(value >= .5)) for row, value in zip(rows, values)]
        models.append(dict(model=name, summary=summarize(rows, values), slices=slices, predictions=predictions))
    return dict(folds=folds, models=models)


def load_dataset(root):
    metadata = read(root/'DATASET.json')
    rows = metadata['rows']
    result = []
    with np.load(root/'DATASET.npz', allow_pickle=False) as arrays:
        for name, family in metadata['families'].items():
            cohort = family['cohort']
            selector = np.ones(len(rows),dtype=bool) if cohort == 'all' else np.array([r['history_available'] for r in rows])
            selected = [r for r,take in zip(rows,selector) if take]
            if cohort not in ('all', 'history'):
                raise ValueError(('Unknown cohort', cohort))
            full = np.asarray(arrays[family.get('array_key', name)], dtype=float)
            if full.ndim != 2 or len(full) != len(rows):
                raise ValueError((name,'All feature matrices must retain the common42-row ordering',full.shape))
            x = full[selector]
            if x.ndim != 2 or len(x) != len(selected) or not np.isfinite(x).all():
                raise ValueError((name, x.shape, len(selected), 'nonfinite or wrong rows'))
            if len(family['feature_names']) != x.shape[1]:
                raise ValueError(('Feature names differ from columns', name))
            result.append((name, family, selected, x))
    return metadata, result


def self_test():
    y = np.array([0, 0, 1, 1])
    assert metric(y, y.astype(float))['roc_auc'] == 1.
    assert metric(y, y.astype(float))['average_precision'] == 1.
    assert metric(y, np.full(4, .5))['roc_auc'] == .5
    assert metric(y, np.full(4, .5))['average_precision'] == .5
    assert metric(np.array([0,1]), np.array([.2,.8]), np.array([9,1]))['roc_auc'] == 1.
    train = np.array([[0.,1.,2.,3.],[1.,2.,0.,2.],[2.,0.,1.,1.],[3.,3.,3.,0.]])
    test = np.array([[1.,1.,1.,1.]])
    a, b, info = reduce_features(train, test)
    changed_a, _, changed_info = reduce_features(train, test*100000)
    assert np.array_equal(a, changed_a) and info == changed_info
    constant_a, constant_b, constant_info = reduce_features(np.ones((4,5)),np.zeros((2,5)))
    assert constant_a.shape == (4,0) and constant_b.shape == (2,0)
    p, fit = fit_predict(a,b,y,np.array(['a','a','b','b']))
    assert np.isfinite(p).all() and fit['gradient_inf'] < 1e-6
    rows = [dict(state_id=str(i),task='toy',scene=i//2,group=str(i//2),index=i%2,
                 delta_sr=int(i%2),history_available=bool(i%2)) for i in range(8)]
    x = np.array([[i%2,float(i),1.] for i in range(8)])
    output = cross_validate(rows,x)
    assert len(output['folds']) == 4
    assert all(len(m['predictions']) == 8 for m in output['models'])
    assert all(set(f['test_state_ids'])=={str(2*int(f['held_out_scene'])),str(2*int(f['held_out_scene'])+1)} for f in output['folds'])
    quadratic_train,quadratic_test=quadratic_features(a,b)
    assert quadratic_train.shape[1] <= 9 and quadratic_test.shape[1] == quadratic_train.shape[1]
    rng=np.random.default_rng(41)
    mixed=rng.normal(size=(12,10));held=rng.normal(size=(3,10))
    ma,mb,mi=preprocess_features(mixed,held,[0,1,2])
    ma2,_,mi2=preprocess_features(mixed,held*1e5,[0,1,2])
    assert np.array_equal(ma,ma2) and mi==mi2
    assert mi['active_nuisance_dimensions']==3 and mi['signal_reduction']['dimensions']==3
    assert np.allclose(ma[:,:3],(mixed[:,:3]-mixed[:,:3].mean(0))/mixed[:,:3].std(0))
    qa,qb=quadratic_features(ma,mb)
    assert qa.shape[1]==27 and qb.shape==(3,27)
    return dict(status='passed', checks=['AUC/AP perfect and tied score cases','weighted metrics',
        'test rows do not affect training scaling/PCA','constant-column removal',
        'regularized optimizer convergence','scene-separated OOF coverage',
        'nuisance columns retained outside signal PCA','six-coordinate quadratic has27 terms'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(),indent=2));return
    metadata,families=load_dataset(args.root)
    results=[]
    for name,family,rows,x in families:
        nuisance=family.get('nuisance_columns',[])
        linear_only=bool(family.get('linear_only',name=='task_phase'))
        result=cross_validate(rows,x,nuisance_columns=nuisance,linear_only=linear_only)
        results.append(dict(family=name,cohort=family['cohort'],input_dimensions=x.shape[1],**result))
    output=dict(protocol=dict(target='delta_sr>0; harm and no-change retained separately in errors',
        validation='Leave one task/scene group out; all preprocessing fitted in training fold only',
        preprocessing='Drop training-constant columns and train z-score; nuisance columns retained without PCA. Signal columns only: PCA3 if more than3 active dimensions, then train z-score retained coordinates. Concatenate controls and signal coordinates. Task-phase baseline linear only.',
        classifiers=list(MODELS),regularization_lambda=LAMBDA,
        objective='Sum normalized training weights*logistic loss +0.5*lambda*L2(slope); intercept unpenalized',
        training_weights='Scene mass equalized first, then total class mass equalized; second operation can alter scene totals',
        fixed_threshold=.5,threshold_operator='>=',hyperparameter_search=False,
        calibration='Class-balanced training probabilities are scores and not calibrated deployment success probabilities',
        interpretation='Development cross-validation after earlier label-informed exploration, not independent validation; no new rollouts or SR'),
        dataset_sha256=sha(args.root/'DATASET.npz'),metadata_sha256=sha(args.root/'DATASET.json'),families=results)
    out=args.root/'results';out.mkdir(parents=True,exist_ok=True)
    (out/'CLASSIFIER_RESULTS.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    flat=[]
    for family in results:
        for model in family['models']:
            flat.extend(dict(family=family['family'],cohort=family['cohort'],model=model['model'],**r) for r in model['predictions'])
    with (out/'classifier_oof_predictions.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    table=[]
    for family in results:
        for model in family['models']:
            s=model['summary']
            table.append(dict(family=family['family'],cohort=family['cohort'],model=model['model'],
                auc=s['state_weighted']['roc_auc'],ap=s['state_weighted']['average_precision'],
                scene_auc=s['scene_equal']['roc_auc'],scene_ap=s['scene_equal']['average_precision'],
                rescue_tp=s['rescue_tp'],rescue_total=s['rescue_total'],harm_fp=s['harm_fp'],harm_total=s['harm_total'],
                tie_fp=s['tie_fp'],tie_total=s['tie_total']))
    (out/'CLASSIFIER_SUMMARY.json').write_text(json.dumps(table,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(table,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
