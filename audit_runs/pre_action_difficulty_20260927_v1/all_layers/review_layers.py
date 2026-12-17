"""Independent all-layer tensor statistics and task-held-out numerical review."""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
from scipy.stats import rankdata
import torch

from io_utils import read, save, sha
from load_data import load_data, RAW

HERE = Path(__file__).resolve().parent


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-10, rtol=2e-10)


def csv_reference(path, expected):
    with path.open(newline='') as stream:
        actual = list(csv.DictReader(stream))
    assert len(actual) == len(expected), path
    for row, reference in zip(actual, expected):
        assert set(row) == set(reference), path
        for name, value in reference.items():
            if value is None:
                assert row[name] == ''
            elif isinstance(value, (int,float)):
                close(float(row[name]), value)
            else:
                assert row[name] == str(value)


def feature_reference(h):
    h = np.asarray(h, dtype=np.float64)
    norms = np.sqrt((h*h).sum(1))
    normalized = np.divide(h, norms[:, None], out=np.zeros_like(h), where=norms[:, None] > 0)
    pairwise = normalized @ normalized.T
    offdiag = ~np.eye(len(h), dtype=bool)
    centered = h - h.mean(0)
    eigen = np.linalg.eigvalsh(centered @ centered.T)
    rank = eigen.sum()**2 / (eigen*eigen).sum() if np.any(eigen) else 0.
    return [np.sqrt((centered*centered).mean(0)).mean(), (1-pairwise[offdiag]).mean(),
            norms.mean(), norms.std(), norms.std()/norms.mean() if norms.mean() else 0., rank]


def review_features():
    data = load_data()
    complete = read(RAW / 'FEATURES_COMPLETE.json')
    archives = read(HERE / 'frozen_v1/STAGE1_INVENTORY.json')['entries']
    catalog = read(HERE / 'frozen_v1/INPUTS.json')['entries']
    torch.set_num_threads(2)
    started = time.monotonic()
    zero_tokens, zero_energy = 0, 0
    for i, (row, old, entry) in enumerate(zip(complete['states'], archives, catalog)):
        path = RAW / row['file']
        assert row['file'] == f'states/state{i:05d}.pt'
        assert sha(path) == row['sha256']
        bundle = torch.load(path, map_location='cpu', weights_only=True)
        assert bundle['id'] == i and bundle['key'] == row['key'] == old['key'] == entry['key']
        assert bundle['layers'] == list(range(30)) and bundle['action_nfe'] == 0
        assert bundle['current_seed'] == 71
        assert sha(entry['current']['file']) == entry['current']['sha256'] == row['source_plan_sha256']
        h = bundle['current_v']
        assert h.shape == (30,98,3072) and h.dtype == torch.bfloat16 and torch.isfinite(h).all()
        assert sha(old['file']) == old['sha256'] == row['archived_l19_sha256']
        old_bundle = torch.load(old['file'], map_location='cpu', weights_only=True)
        assert old_bundle['key'] == row['key'] and old_bundle['current_seed'] == 71
        assert old_bundle['layer'] == 19 and old_bundle['feature'] == 'V'
        old_v = old_bundle['current']
        assert old_v.shape == (98,3072) and old_v.dtype == torch.bfloat16
        diff = h[19].float() - old_v.float()
        assert torch.equal(h[19],old_v) == row['l19_equal']
        close(float(diff.norm()/old_v.float().norm().clamp_min(1e-12)), row['l19_relative_l2'])
        h[19] = old_v
        for layer in range(30):
            values = h[layer].double().numpy()
            close(data['X'][i,layer*6:(layer+1)*6], feature_reference(values))
            zero_tokens += int((np.linalg.norm(values,axis=1) == 0).sum())
            zero_energy += int(np.square(values-values.mean(0)).sum() == 0)
        tail = np.asarray(entry['prior_normalized_16x7'], dtype=np.float64)
        first = tail[1:] - tail[:-1]
        second = first[1:] - first[:-1]
        close(data['X'][i,180:], [np.sqrt((first*first).sum(1)).mean(),
                                 np.sqrt((second*second).sum(1)).mean()])
        if i % 100 == 0:
            print('ALL_LAYER_FEATURE_REVIEW', i, flush=True)
    save(HERE / 'FEATURE_REVIEW.json', dict(passed=True, states=772, layers=30,
        primary_features_per_layer=6, all_raw_tensor_hashes_verified=True,
        independent_pairwise_and_eigenvalue_formulas=True, archived_l19_reused=True,
        controls_independently_recomputed=True, action_nfe=0, zero_tokens=zero_tokens,
        zero_centered_energy_layer_states=zero_energy, elapsed_seconds=time.monotonic()-started,
        features_sha256=sha(RAW / 'FEATURES.npz'), raw_complete_sha256=sha(RAW / 'FEATURES_COMPLETE.json'),
        reviewer_sha256=sha(__file__)))
    print('ALL_LAYER_FEATURE_REVIEW_PASSED', flush=True)


def fit_reference(x, y, test):
    mean, scale = x.mean(0), x.std(0)
    scale = np.where(scale > 1e-12, scale, 1.)
    z = (x-mean)/scale
    k = x.shape[1]
    beta = np.linalg.lstsq(np.vstack([z, np.eye(k)]),
                           np.concatenate([y-y.mean(), np.zeros(k)]), rcond=None)[0]
    return y.mean()+((test-mean)/scale)@beta


def rho(a,b):
    if len(a) < 3 or len(set(a)) < 2 or len(set(b)) < 2:
        return None
    return float(np.corrcoef(rankdata(a), rankdata(b))[0,1])


def task_demean(a,tasks):
    return np.array([value - a[tasks == task].mean() for value,task in zip(a,tasks)])


def metrics_reference(y, pred, tasks, reported):
    residual = y-pred
    close(reported['mae'], np.abs(residual).mean())
    close(reported['rmse'], np.sqrt(np.square(residual).mean()))
    close(reported['r2'], 1-np.square(residual).sum()/np.square(y-y.mean()).sum())
    close(reported['macro_task_mae'], np.mean([np.abs(residual[tasks==t]).mean() for t in set(tasks)]))
    close(reported['prediction_outside_1_to_10_fraction'], ((pred<1)|(pred>10)).mean())
    assert len(reported['per_task']) == len(set(tasks))
    for row in reported['per_task']:
        mask = tasks == row['task']
        assert row['states'] == mask.sum()
        close(row['mae'], np.abs(residual[mask]).mean())
        close(row['rmse'], np.sqrt(np.square(residual[mask]).mean()))
        close(row['bias'], residual[mask].mean())


def association_reference(c, y, tasks, s, reported):
    for name, expected in [('pooled_rho',rho(c,y)),
        ('task_demeaned_rho',rho(task_demean(c,tasks),task_demean(y,tasks))), ('rho_with_s',rho(c,s))]:
        if expected is None:
            assert reported[name] is None
        else:
            close(reported[name], expected)
    signs = dict(positive=0,negative=0,zero=0,undefined=0)
    values = []
    assert len(reported['per_task']) == len(set(tasks))
    for row in reported['per_task']:
        mask = tasks == row['task']
        expected = rho(c[mask],y[mask])
        if expected is None:
            assert row['rho'] is None
            signs['undefined'] += 1
        else:
            close(row['rho'],expected)
            values.append(expected)
            signs['positive' if expected>0 else 'negative' if expected<0 else 'zero'] += 1
    assert signs == reported['signs']
    if values:
        close(reported['per_task_rho_median'],np.median(values))


def spread_reference(values,tasks,reported):
    assert reported['states'] == len(values) and reported['tasks'] == len(set(tasks))
    for name,expected in [('mean',values.mean() if len(values) else None),
                          ('variance',values.var() if len(values) else None)]:
        if expected is None:
            assert reported[name] is None
        else:
            close(reported[name],expected)
    eligible = sorted(t for t in set(tasks) if (tasks==t).sum()>=3)
    assert reported['eligible_tasks'] == len(eligible)
    assert [r['task'] for r in reported['task_means']] == eligible
    means = []
    for row in reported['task_means']:
        mask = tasks == row['task']
        assert row['states'] == mask.sum()
        close(row['mean'],values[mask].mean())
        means.append(values[mask].mean())
    if len(means)>=2:
        close(reported['task_mean_spread'],max(means)-min(means))
        close(reported['task_mean_variance'],np.var(means))
    else:
        assert reported['task_mean_spread'] is None and reported['task_mean_variance'] is None


def review_statistics():
    data = load_data()
    x,s,y,tasks = [data[k] for k in ('X','s','y','tasks')]
    names = data['names'].tolist()
    root = HERE / 'analysis_v1'
    summary, folds = read(root / 'SUMMARY.json'), read(root / 'FOLDS.json')
    for name,digest in summary['analysis_files'].items():
        assert sha(HERE / name) == digest
    assert summary['candidate_names'] == names
    assert summary['raw_complete_sha256'] == sha(RAW / 'FEATURES_COMPLETE.json')
    assert summary['feature_matrix_sha256'] == sha(RAW / 'FEATURES.npz')
    with np.load(root / 'OOF.npz',allow_pickle=False) as f:
        oof = {k:f[k].copy() for k in f.files}
    for name in ('tasks','keys','y'):
        np.testing.assert_array_equal(oof[name],data[name])
    unique = sorted(set(tasks))
    assert oof['nested'].shape == (772,3)
    assert oof['c_only'].shape == oof['s_plus_c'].shape == (772,182)
    assert len(folds['nested']) == 28
    started = time.monotonic()
    for task in unique:
        test, train = tasks==task, tasks!=task
        base = fit_reference(s[train,None],y[train],s[test,None])
        close(base,oof['s_only'][test])
        for i,name in enumerate(names):
            combined = np.column_stack([s,x[:,i]])
            close(fit_reference(x[train,i:i+1],y[train],x[test,i:i+1]),oof['c_only'][test,i])
            close(fit_reference(combined[train],y[train],combined[test]),oof['s_plus_c'][test,i])
            for kind in ('c_only','s_plus_c'):
                fixed, = [f for f in folds['fixed'][name][kind] if f['test_task']==task]
                assert fixed['train_tasks'] == sorted(set(tasks[train]))
                np.testing.assert_array_equal(fixed['test_indices'],np.flatnonzero(test))
        fold, = [r for r in folds['nested'] if r['test_task']==task]
        assert fold['train_tasks'] == sorted(set(tasks[train]))
        np.testing.assert_array_equal(fold['test_indices'],np.flatnonzero(test))
        scores = []
        for i in range(180):
            combined = np.column_stack([s,x[:,i]])
            errors = []
            for inner in unique:
                if inner == task:
                    continue
                itest = tasks == inner
                itraining = train & ~itest
                assert not np.any(test&itraining) and not np.any(test&itest)
                pred = fit_reference(combined[itraining],y[itraining],combined[itest])
                errors.append(np.abs(y[itest]-pred).mean())
            scores.append(float(np.mean(errors)))
        close(scores,fold['inner_macro_mae'])
        winner = int(np.argmin(scores))
        assert winner == fold['selected_index'] and names[winner] == fold['selected_name']
        np.testing.assert_array_equal(oof['nested'][test,0],oof['s_only'][test])
        np.testing.assert_array_equal(oof['nested'][test,1],oof['c_only'][test,winner])
        np.testing.assert_array_equal(oof['nested'][test,2],oof['s_plus_c'][test,winner])
        print('ALL_LAYER_NESTED_REVIEW',task,flush=True)
    association_reference(s,y,tasks,s,summary['s_association'])
    metrics_reference(y,oof['s_only'],tasks,summary['baseline'])
    assert len(summary['candidates']) == 182
    for i,row in enumerate(summary['candidates']):
        assert row['name']==names[i] and row['family']==('primary' if i<180 else 'control')
        association_reference(x[:,i],y,tasks,s,row)
        metrics_reference(y,oof['c_only'][:,i],tasks,row['c_only'])
        metrics_reference(y,oof['s_plus_c'][:,i],tasks,row['s_plus_c'])
        close(row['macro_mae_improvement'],summary['baseline']['macro_task_mae']-row['s_plus_c']['macro_task_mae'])
    selected = min(summary['candidates'][:180],key=lambda r:r['s_plus_c']['macro_task_mae'])['name']
    assert selected == summary['strongest_fixed_candidate_exploratory']
    for i,name in enumerate(('s_only','c_only','s_plus_c')):
        metrics_reference(y,oof['nested'][:,i],tasks,summary['nested'][name])
    close(summary['nested_macro_mae_improvement'],summary['baseline']['macro_task_mae']-
          summary['nested']['s_plus_c']['macro_task_mae'])
    for name in names[:180]:
        assert summary['nested_selection_frequency'][name] == sum(f['selected_name']==name for f in folds['nested'])
    for row in summary['nested_per_task_changes']:
        mask = tasks==row['task']
        b = np.abs(y[mask]-oof['s_only'][mask]).mean()
        c = np.abs(y[mask]-oof['nested'][mask,2]).mean()
        close([row['baseline_mae'],row['combined_mae'],row['improvement']],[b,c,b-c])
    assert summary['nested_improved_tasks']==sum(r['improvement']>0 for r in summary['nested_per_task_changes'])
    assert summary['nested_worsened_tasks']==sum(r['improvement']<0 for r in summary['nested_per_task_changes'])
    np.testing.assert_array_equal(summary['fixed_s_bin_edges'],data['s_bin_edges'])
    for b,row in enumerate(summary['within_s_bins']):
        mask = data['s_bins']==b
        assert row['bin']==b+1
        spread_reference(y[mask],tasks[mask],row['raw'])
        spread_reference((y-oof['s_only'])[mask],tasks[mask],row['s_only_residual'])
        spread_reference((y-oof['nested'][:,2])[mask],tasks[mask],row['nested_s_plus_c_residual'])
    description = summary['descriptive_2d']
    assert description['candidate']==selected
    c = x[:,names.index(selected)]
    edges = np.quantile(c,[1/3,2/3])
    close(edges,description['c_tertile_edges'])
    cbins = np.searchsorted(edges,c,side='right')
    for cell in description['cells']:
        mask = (data['s_bins']==cell['s_bin']-1)&(cbins==cell['c_bin']-1)
        spread_reference(y[mask],tasks[mask],cell)
    csv_reference(root/'candidate_summary.csv',[dict(name=r['name'],family=r['family'],
        pooled_rho=r['pooled_rho'],task_demeaned_rho=r['task_demeaned_rho'],**r['signs'],
        c_only_macro_mae=r['c_only']['macro_task_mae'],sc_macro_mae=r['s_plus_c']['macro_task_mae'],
        sc_pooled_mae=r['s_plus_c']['mae'],macro_mae_improvement=r['macro_mae_improvement'])
        for r in summary['candidates']])
    csv_reference(root/'per_task_correlations.csv',[dict(candidate=r['name'],**t)
        for r in summary['candidates'] for t in r['per_task']])
    csv_reference(root/'nested_per_task.csv',summary['nested_per_task_changes'])
    csv_reference(root/'within_s_bins.csv',[dict(bin=r['bin'],states=r['raw']['states'],
        raw_variance=r['raw']['variance'],raw_task_spread=r['raw']['task_mean_spread'],
        baseline_residual_variance=r['s_only_residual']['variance'],
        combined_residual_variance=r['nested_s_plus_c_residual']['variance'],
        baseline_task_residual_spread=r['s_only_residual']['task_mean_spread'],
        combined_task_residual_spread=r['nested_s_plus_c_residual']['task_mean_spread'])
        for r in summary['within_s_bins']])
    csv_reference(root/'descriptive_2d.csv',[{k:v for k,v in r.items() if k!='task_means'}
        for r in description['cells']])
    save(HERE / 'STATISTICAL_REVIEW.json',dict(passed=True,states=772,tasks=28,candidates=182,
        primary_nested_candidates=180,all_fixed_oof_predictions_checked=True,
        all_28_nested_scores_checked_by_augmented_lstsq=True, all_associations_checked=True,
        all_metrics_and_bin_diagnostics_checked=True, all_csv_tables_checked=True, outer_tasks_excluded=True,
        artifacts={p.name:sha(p) for p in sorted(root.iterdir()) if p.is_file()},
        reviewer_sha256=sha(__file__), elapsed_seconds=time.monotonic()-started))
    print('ALL_LAYER_STATISTICAL_REVIEW_PASSED',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['features','statistics'])
    args = parser.parse_args()
    (review_features if args.mode=='features' else review_statistics)()
