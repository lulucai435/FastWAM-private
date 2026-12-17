"""Small ridge probes with train-only scaling and task-isolated selection."""
import numpy as np


def ridge_predict(train_x, train_y, test_x, alpha=1.):
    x, y, test = (np.asarray(a, dtype=np.float64) for a in (train_x, train_y, test_x))
    if x.ndim != 2 or test.ndim != 2 or x.shape[1] != test.shape[1] or len(x) != len(y):
        raise ValueError('Invalid regression shapes')
    if not all(np.isfinite(a).all() for a in (x, y, test)) or len(x) < 2 or alpha < 0:
        raise ValueError('Invalid regression data')
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.)
    z = (x-mean)/scale
    target_mean = y.mean()
    coef = np.linalg.solve(z.T@z + alpha*np.eye(x.shape[1]), z.T@(y-target_mean))
    prediction = target_mean + ((test-mean)/scale)@coef
    return prediction, dict(mean=mean.tolist(), scale=scale.tolist(), coef=coef.tolist(),
                            intercept=float(target_mean), alpha=alpha)


def metrics(y, prediction, tasks):
    y, prediction, tasks = np.asarray(y), np.asarray(prediction), np.asarray(tasks)
    residual = y-prediction
    task_rows = []
    for task in sorted(set(tasks)):
        mask = tasks == task
        task_rows.append(dict(task=str(task), states=int(mask.sum()),
            mae=float(np.abs(residual[mask]).mean()), rmse=float(np.sqrt(np.square(residual[mask]).mean())),
            bias=float(residual[mask].mean())))
    denominator = float(np.square(y-y.mean()).sum())
    return dict(mae=float(np.abs(residual).mean()), rmse=float(np.sqrt(np.square(residual).mean())),
        r2=1-float(np.square(residual).sum())/denominator if denominator else None,
        macro_task_mae=float(np.mean([r['mae'] for r in task_rows])),
        prediction_outside_1_to_10_fraction=float(((prediction < 1)|(prediction > 10)).mean()),
        per_task=task_rows)


def task_oof(x, y, tasks):
    x, y, tasks = np.asarray(x), np.asarray(y), np.asarray(tasks)
    if len(set(tasks)) < 2:
        raise ValueError('Need at least two tasks')
    prediction = np.full(len(y), np.nan)
    folds = []
    for task in sorted(set(tasks)):
        test = tasks == task
        prediction[test], fit = ridge_predict(x[~test], y[~test], x[test])
        folds.append(dict(test_task=str(task), train_tasks=sorted(set(tasks[~test])),
                          test_indices=np.flatnonzero(test).tolist(), fit=fit))
    assert np.isfinite(prediction).all()
    return prediction, folds


def nested_select(s, candidates, y, tasks):
    """Select from primary candidates only; outer target values never enter selection."""
    s, candidates, y, tasks = (np.asarray(a) for a in (s, candidates, y, tasks))
    if len(set(tasks)) < 3:
        raise ValueError('Nested task validation needs >=3 tasks')
    predictions = np.full((len(y), 3), np.nan)  # s only, selected c only, s+c
    folds = []
    for task in sorted(set(tasks)):
        test = tasks == task
        train = ~test
        scores = []
        for column in range(candidates.shape[1]):
            x = np.column_stack([s[train], candidates[train, column]])
            inner_prediction, _ = task_oof(x, y[train], tasks[train])
            scores.append(metrics(y[train], inner_prediction, tasks[train])['macro_task_mae'])
        winner = int(np.argmin(scores))
        fits = []
        xs = [s[:, None], candidates[:, winner: winner+1], np.column_stack([s, candidates[:, winner]])]
        for column, x in enumerate(xs):
            predictions[test, column], fit = ridge_predict(x[train], y[train], x[test])
            fits.append(fit)
        folds.append(dict(test_task=str(task), train_tasks=sorted(set(tasks[train])),
            test_indices=np.flatnonzero(test).tolist(), inner_task_count=len(set(tasks[train])),
            selected_index=winner, inner_macro_mae=scores, fits=fits))
    assert np.isfinite(predictions).all()
    return predictions, folds
