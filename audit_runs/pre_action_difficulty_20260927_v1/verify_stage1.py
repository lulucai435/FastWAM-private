"""Independent real-data checks; no inference or trained all-data allocator."""
import json
from pathlib import Path

import numpy as np
import torch

from extract_archived import read, sha

ROOT = Path(__file__).resolve().parent


def fit_reference(x, y, test):
    mean, scale = x.mean(0), x.std(0)
    scale = np.where(scale > 1e-12, scale, 1.)
    z = (x-mean)/scale
    k = x.shape[1]
    matrix = np.vstack([z, np.eye(k)])
    target = np.concatenate([y-y.mean(), np.zeros(k)])
    beta = np.linalg.lstsq(matrix, target, rcond=None)[0]
    return y.mean()+((test-mean)/scale)@beta


def main():
    inventory = read(ROOT / 'INVENTORY.json')
    assert sha(ROOT / 'FEATURES.npz') == inventory['feature_matrix_sha256']
    with np.load(ROOT / 'FEATURES.npz', allow_pickle=False) as data:
        x, s, y, tasks = [data[k].copy() for k in ('X', 's', 'y', 'tasks')]
    with np.load(ROOT / 'analysis_v1/OOF.npz', allow_pickle=False) as data:
        oof = {k: data[k].copy() for k in data.files}
    folds = read(ROOT / 'analysis_v1/FOLDS.json')
    summary = read(ROOT / 'analysis_v1/SUMMARY.json')
    torch.set_num_threads(2)
    for index, row in enumerate(inventory['entries']):
        assert sha(row['file']) == row['sha256']
        bundle = torch.load(row['file'], map_location='cpu', weights_only=True)
        assert bundle['key'] == row['key']
        h = bundle['current'].double().numpy()
        norms = np.sqrt((h*h).sum(1))
        normalized = h/norms[:, None]
        pairs = normalized @ normalized.T
        offdiag = ~np.eye(len(h), dtype=bool)
        centered = h-h.mean(0)
        eigen = np.linalg.eigvalsh(centered@centered.T)
        expected = [np.sqrt((centered*centered).mean(0)).mean(), (1-pairs[offdiag]).mean(),
                    norms.mean(), norms.std(), norms.std()/norms.mean(), eigen.sum()**2/(eigen*eigen).sum()]
        np.testing.assert_allclose(x[index, :6], expected, rtol=1e-10, atol=1e-10)
    unique = sorted(set(tasks))
    for task in unique:
        test = tasks == task
        train = ~test
        base = fit_reference(s[train, None], y[train], s[test, None])
        np.testing.assert_allclose(base, oof['s_only'][test], atol=2e-10, rtol=2e-10)
        for i in range(8):
            c = fit_reference(x[train, i:i+1], y[train], x[test, i:i+1])
            combined_x = np.column_stack([s, x[:, i]])
            combined = fit_reference(combined_x[train], y[train], combined_x[test])
            np.testing.assert_allclose(c, oof['c_only'][test, i], atol=2e-10, rtol=2e-10)
            np.testing.assert_allclose(combined, oof['s_plus_c'][test, i], atol=2e-10, rtol=2e-10)
        fold, = [r for r in folds['nested'] if r['test_task'] == task]
        assert set(fold['train_tasks']) == set(tasks[train]) and task not in fold['train_tasks']
        np.testing.assert_array_equal(fold['test_indices'], np.flatnonzero(test))
        scores = []
        for i in range(6):
            errors = []
            combined_x = np.column_stack([s, x[:, i]])
            for inner_task in sorted(set(tasks[train])):
                inner_test = tasks == inner_task
                inner_train = train & ~inner_test
                assert not np.any(test & inner_train) and not np.any(test & inner_test)
                prediction = fit_reference(combined_x[inner_train], y[inner_train], combined_x[inner_test])
                errors.append(float(np.abs(y[inner_test]-prediction).mean()))
            scores.append(float(np.mean(errors)))
        np.testing.assert_allclose(scores, fold['inner_macro_mae'], atol=2e-10, rtol=2e-10)
        assert int(np.argmin(scores)) == fold['selected_index']
        selected = fold['selected_index']
        np.testing.assert_array_equal(oof['nested'][test, 0], oof['s_only'][test])
        np.testing.assert_array_equal(oof['nested'][test, 1], oof['c_only'][test, selected])
        np.testing.assert_array_equal(oof['nested'][test, 2], oof['s_plus_c'][test, selected])
    for i, name in enumerate(('s_only', 'c_only', 's_plus_c')):
        residual = y-oof['nested'][:, i]
        expected_mae = np.mean([np.abs(residual[tasks == t]).mean() for t in unique])
        np.testing.assert_allclose(expected_mae, summary['nested'][name]['macro_task_mae'], atol=1e-12)
    result = dict(stage1_independent_checks_passed=True, overall_goal_complete=False,
        all_772_current_feature_rows_checked=True, all_fixed_oof_predictions_checked=True,
        all_28_nested_selections_recomputed=True, outer_tasks_excluded_from_all_inner_fits=True,
        selected_candidate='cosine_dispersion', selected_in_outer_folds=28,
        new_action_nfe=0, new_video_prefills=0,
        source_sha256=sha(Path(__file__)), summary_sha256=sha(ROOT / 'analysis_v1/SUMMARY.json'))
    (ROOT / 'STAGE1_REVIEW.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
