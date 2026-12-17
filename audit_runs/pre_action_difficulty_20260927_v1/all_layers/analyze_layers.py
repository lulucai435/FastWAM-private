"""Fixed candidate associations, task-held-out ridge and nested feature selection."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from io_utils import sha, read
from feature_defs import PRIMARY as FAMILIES, CONTROLS
from models import metrics, task_oof
from batched_models import nested_select
from load_data import load_data, RAW

PRIMARY = tuple(f'l{layer:02d}/V/{name}' for layer in range(30) for name in FAMILIES)

ROOT = Path(__file__).resolve().parent


def correlation(x, y):
    if len(x) < 3 or len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return None
    return float(spearmanr(x, y).statistic)


def demean(x, tasks):
    result = np.asarray(x, dtype=np.float64).copy()
    for task in set(tasks):
        mask = tasks == task
        result[mask] -= result[mask].mean()
    return result


def association(x, y, tasks, s):
    rows = [dict(task=str(t), states=int((tasks == t).sum()), rho=correlation(x[tasks == t], y[tasks == t]))
            for t in sorted(set(tasks))]
    values = [r['rho'] for r in rows if r['rho'] is not None]
    return dict(pooled_rho=correlation(x, y), task_demeaned_rho=correlation(demean(x, tasks), demean(y, tasks)),
        rho_with_s=correlation(x, s), per_task=rows,
        signs=dict(positive=sum(v > 0 for v in values), negative=sum(v < 0 for v in values),
                   zero=sum(v == 0 for v in values), undefined=len(rows)-len(values)),
        per_task_rho_median=float(np.median(values)) if values else None)


def spread(values, tasks):
    values, tasks = np.asarray(values), np.asarray(tasks)
    task_means = [dict(task=str(t), states=int((tasks == t).sum()), mean=float(values[tasks == t].mean()))
                  for t in sorted(set(tasks)) if (tasks == t).sum() >= 3]
    means = [r['mean'] for r in task_means]
    return dict(states=len(values), tasks=len(set(tasks)), mean=float(values.mean()) if len(values) else None,
        variance=float(values.var()) if len(values) else None,
        eligible_tasks=len(means), task_means=task_means,
        task_mean_spread=max(means)-min(means) if len(means) >= 2 else None,
        task_mean_variance=float(np.var(means)) if len(means) >= 2 else None)


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    output = ROOT / 'analysis_v1'
    if output.exists():
        raise FileExistsError('Preserve completed analysis; use a new version')
    archive = load_data()
    x, s, y, tasks, keys, bins = [archive[k] for k in ('X', 's', 'y', 'tasks', 'keys', 's_bins')]
    names = archive['names'].tolist()
    bin_edges = archive['s_bin_edges'].tolist()
    assert names == list(PRIMARY+CONTROLS)
    baseline, baseline_folds = task_oof(s[:, None], y, tasks)
    baseline_metrics = metrics(y, baseline, tasks)
    candidate_rows, predictions, fold_records = [], {}, {}
    for i, name in enumerate(names):
        c_only, c_folds = task_oof(x[:, i:i+1], y, tasks)
        combined, sc_folds = task_oof(np.column_stack([s, x[:, i]]), y, tasks)
        c_metrics, sc_metrics = metrics(y, c_only, tasks), metrics(y, combined, tasks)
        candidate_rows.append(dict(name=name, family='primary' if i < len(PRIMARY) else 'control',
            **association(x[:, i], y, tasks, s), c_only=c_metrics, s_plus_c=sc_metrics,
            macro_mae_improvement=baseline_metrics['macro_task_mae']-sc_metrics['macro_task_mae']))
        predictions[name] = dict(c_only=c_only, s_plus_c=combined)
        fold_records[name] = dict(c_only=c_folds, s_plus_c=sc_folds)
    winner = min(candidate_rows[:len(PRIMARY)], key=lambda r: r['s_plus_c']['macro_task_mae'])['name']
    print('FIXED_CANDIDATE_COMPARISONS_COMPLETE; running nested task selection', flush=True)
    nested, nested_folds = nested_select(s, x[:, :len(PRIMARY)], y, tasks)
    np.testing.assert_array_equal(nested[:, 0], baseline)
    frequency = {name: 0 for name in PRIMARY}
    for fold in nested_folds:
        fold['selected_name'] = PRIMARY[fold['selected_index']]
        frequency[fold['selected_name']] += 1
    nested_metrics = {name: metrics(y, nested[:, i], tasks)
                      for i, name in enumerate(('s_only', 'c_only', 's_plus_c'))}
    baseline_tasks = {r['task']: r for r in baseline_metrics['per_task']}
    changes = [dict(task=r['task'], states=r['states'], baseline_mae=baseline_tasks[r['task']]['mae'],
                    combined_mae=r['mae'], improvement=baseline_tasks[r['task']]['mae']-r['mae'])
               for r in nested_metrics['s_plus_c']['per_task']]
    diagnostics = []
    for b in range(5):
        mask = bins == b
        diagnostics.append(dict(bin=b+1, raw=spread(y[mask], tasks[mask]),
            s_only_residual=spread((y-baseline)[mask], tasks[mask]),
            nested_s_plus_c_residual=spread((y-nested[:, 2])[mask], tasks[mask])))
    named_c = x[:, names.index(winner)]
    c_edges = np.quantile(named_c, [1/3, 2/3])
    c_bins = np.searchsorted(c_edges, named_c, side='right')
    cells = [dict(s_bin=b+1, c_bin=c+1, **spread(y[(bins == b)&(c_bins == c)], tasks[(bins == b)&(c_bins == c)]))
             for b in range(5) for c in range(3)]
    result = dict(states=len(y), tasks=len(set(tasks)), primary_delta=.01, alpha=1.,
        feature_coverage='All30 current Video-DiT V layers; archived l19 reused', candidate_names=names,
        s_association=association(s, y, tasks, s), baseline=baseline_metrics,
        candidates=candidate_rows, strongest_fixed_candidate_exploratory=winner,
        nested=nested_metrics, nested_selection_frequency=frequency, nested_per_task_changes=changes,
        nested_macro_mae_improvement=baseline_metrics['macro_task_mae']-nested_metrics['s_plus_c']['macro_task_mae'],
        nested_improved_tasks=sum(r['improvement'] > 0 for r in changes),
        nested_worsened_tasks=sum(r['improvement'] < 0 for r in changes),
        fixed_s_bin_edges=bin_edges, within_s_bins=diagnostics,
        descriptive_2d=dict(candidate=winner, c_tertile_edges=c_edges.tolist(), cells=cells,
                            warning='Exploratory full-cohort feature-only bins; support differs across cells'),
        verdict='PENDING_REVIEW', incremental_information='PENDING_REVIEW',
        feature_matrix_sha256=sha(RAW / 'FEATURES.npz'), protocol_sha256=sha(ROOT / 'frozen_v1/PROTOCOL.md'),
        raw_complete_sha256=sha(RAW / 'FEATURES_COMPLETE.json'),
        analysis_files={name: sha(ROOT / name) for name in ('analyze_layers.py','batched_models.py',
            'models.py','load_data.py','io_utils.py','feature_defs.py')})
    output.mkdir()
    (output / 'SUMMARY.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    (output / 'FOLDS.json').write_text(json.dumps(dict(baseline=baseline_folds, fixed=fold_records,
        nested=nested_folds), indent=2, allow_nan=False)+'\n')
    np.savez_compressed(output / 'OOF.npz', s_only=baseline, nested=nested,
        c_only=np.stack([predictions[name]['c_only'] for name in names], axis=1),
        s_plus_c=np.stack([predictions[name]['s_plus_c'] for name in names], axis=1), tasks=tasks, keys=keys, y=y)
    write_csv(output / 'candidate_summary.csv', [dict(name=r['name'], family=r['family'],
        pooled_rho=r['pooled_rho'], task_demeaned_rho=r['task_demeaned_rho'], **r['signs'],
        c_only_macro_mae=r['c_only']['macro_task_mae'], sc_macro_mae=r['s_plus_c']['macro_task_mae'],
        sc_pooled_mae=r['s_plus_c']['mae'], macro_mae_improvement=r['macro_mae_improvement']) for r in candidate_rows])
    write_csv(output / 'per_task_correlations.csv', [dict(candidate=r['name'], **t)
        for r in candidate_rows for t in r['per_task']])
    write_csv(output / 'nested_per_task.csv', changes)
    write_csv(output / 'within_s_bins.csv', [dict(bin=r['bin'], states=r['raw']['states'],
        raw_variance=r['raw']['variance'], raw_task_spread=r['raw']['task_mean_spread'],
        baseline_residual_variance=r['s_only_residual']['variance'],
        combined_residual_variance=r['nested_s_plus_c_residual']['variance'],
        baseline_task_residual_spread=r['s_only_residual']['task_mean_spread'],
        combined_task_residual_spread=r['nested_s_plus_c_residual']['task_mean_spread']) for r in diagnostics])
    write_csv(output / 'descriptive_2d.csv', [{k:v for k,v in r.items() if k != 'task_means'} for r in cells])
    print(json.dumps(dict(strongest_exploratory=winner, baseline_macro_mae=baseline_metrics['macro_task_mae'],
        nested_macro_mae=nested_metrics['s_plus_c']['macro_task_mae'], selection_frequency=frequency), indent=2), flush=True)


if __name__ == '__main__':
    main()
