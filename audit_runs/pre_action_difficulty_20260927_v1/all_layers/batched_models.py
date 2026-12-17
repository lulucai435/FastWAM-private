"""Same two-variable ridge probes, batched over candidates for nested LOTO."""
import numpy as np
from models import ridge_predict


def batched_sc_predict(train_s, train_c, y, test_s, test_c):
    s, c, y, ts, tc = (np.asarray(a, dtype=np.float64)
                       for a in (train_s, train_c, y, test_s, test_c))
    if c.ndim != 2 or tc.ndim != 2 or c.shape[1] != tc.shape[1] or len(s) != len(c) or len(y) != len(s):
        raise ValueError('Invalid batched ridge shapes')
    if len(s) < 2 or len(ts) != len(tc) or not all(np.isfinite(a).all() for a in (s,c,y,ts,tc)):
        raise ValueError('Invalid batched ridge data')
    sm, cm, ym = s.mean(), c.mean(0), y.mean()
    ss, cs = s.std(), c.std(0)
    ss = ss if ss > 1e-12 else 1.
    cs = np.where(cs > 1e-12, cs, 1.)
    z, w, v = (s-sm)/ss, (c-cm)/cs, y-ym
    aa = z@z + 1.
    dd = (w*w).sum(0) + 1.
    ab = (z[:, None]*w).sum(0)
    av = z@v
    bv = (w*v[:, None]).sum(0)
    determinant = aa*dd - ab*ab
    beta_s = (dd*av - ab*bv)/determinant
    beta_c = (aa*bv - ab*av)/determinant
    return ym + ((ts-sm)/ss)[:, None]*beta_s + ((tc-cm)/cs)*beta_c


def nested_select(s, candidates, y, tasks):
    s, candidates, y, tasks = (np.asarray(a) for a in (s, candidates, y, tasks))
    unique = sorted(set(tasks))
    if len(unique) < 3:
        raise ValueError('Need at least three tasks')
    prediction = np.full((len(y), 3), np.nan)
    folds = []
    for task in unique:
        test = tasks == task
        train = ~test
        errors = []
        for inner in unique:
            if inner == task:
                continue
            itest = tasks == inner
            itraining = train & ~itest
            inner_prediction = batched_sc_predict(s[itraining], candidates[itraining], y[itraining],
                                                   s[itest], candidates[itest])
            errors.append(np.abs(y[itest, None] - inner_prediction).mean(0))
        scores = np.mean(errors, axis=0)
        winner = int(np.argmin(scores))
        fits = []
        xs = [s[:, None], candidates[:, winner:winner+1], np.column_stack([s, candidates[:, winner]])]
        for i, x in enumerate(xs):
            prediction[test, i], fit = ridge_predict(x[train], y[train], x[test])
            fits.append(fit)
        folds.append(dict(test_task=str(task), train_tasks=sorted(set(tasks[train])),
            test_indices=np.flatnonzero(test).tolist(), inner_task_count=len(unique)-1,
            selected_index=winner, inner_macro_mae=scores.tolist(), fits=fits))
    assert np.isfinite(prediction).all()
    return prediction, folds
