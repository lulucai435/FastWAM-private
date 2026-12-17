"""Independent post-run checks; do not modify the frozen collector or GPU data."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = Path('/data/ckpt/FastWAM/audits/20260927_prior_guided_compute_v1')


def read(path):
    return json.loads(path.read_text())


def ranks(values):
    # Deliberately use a Python tie-group implementation, not scipy rankdata.
    ordered = sorted(range(len(values)), key=lambda i: values[i])
    output = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        for i in ordered[start:end]:
            output[i] = (start + 1 + end) / 2
        start = end
    return output


def rho(a, b):
    if len(a) < 3 or len(set(a)) < 2 or len(set(b)) < 2:
        return None
    a, b = ranks(a), ranks(b)
    a, b = a-a.mean(), b-b.mean()
    return float(np.sum(a*b) / np.sqrt(np.sum(a*a)*np.sum(b*b)))


def equal(actual, expected):
    if expected is None:
        assert actual is None
    else:
        np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-12)


def main():
    catalog = read(ROOT / 'frozen_v1/INPUTS.json')
    summary = read(ROOT / 'verified_analysis_v1/SUMMARY.json')
    worker_summary = read(RAW / 'analysis/SUMMARY.json')
    assert summary == worker_summary
    entries = catalog['entries']
    signals = np.array([e['signal'] for e in entries])
    with np.load(catalog['signal_artifact'], allow_pickle=False) as data:
        assert data['transition_keys'].tolist() == [str(e['key']) for e in entries]
        np.testing.assert_array_equal(data['scores'], [e['seed_distances'] for e in entries])
        np.testing.assert_array_equal(signals, data['scores'].mean(axis=1))
    tasks = np.array([f"{e['key'][0]}/task{e['key'][1]}" for e in entries])
    episodes = {tuple(e['key'][:3]) for e in entries}
    assert len(set(tasks)) == 28 and len(episodes) == 84 and len(entries) == 772
    bins = np.searchsorted(np.quantile(signals, [.2, .4, .6, .8]), signals, side='right')
    np.testing.assert_array_equal(bins, [e['signal_bin'] for e in entries])
    errors = []
    for entry in entries:
        with np.load(RAW / f"state{entry['id']:05d}/arrays.npz", allow_pickle=False) as data:
            actions = data['actions']
            # Independent scalar-position loop accumulated in float64; check the
            # specified float32 reduction but retain its original threshold labels.
            row = [float(np.sqrt(sum(float(actions[n, h, d]-actions[9, h, d])**2
                    for h in range(16) for d in range(7)) / 112.)) for n in range(10)]
            np.testing.assert_allclose(data['errors'], row, rtol=2e-6, atol=1e-8)
            errors.append(data['errors'].copy())
    errors = np.stack(errors)
    assert np.isfinite(errors).all() and np.all(errors[:, 9] == 0)
    per_task_rhos = None
    for threshold in summary['thresholds']:
        delta = threshold['delta']
        # Work backward one entry at a time; no maximum-accumulate or argmax.
        labels, first_hits = [], []
        for row in errors.astype(np.float64):
            n = 10
            for j in range(8, -1, -1):
                if row[j] >= delta:
                    break
                n = j + 1
            labels.append(n)
            first_hits.append(next(i+1 for i, value in enumerate(row) if value < delta))
        labels = np.array(labels)
        np.testing.assert_array_equal(labels, threshold['nstar'])
        np.testing.assert_array_equal(first_hits, threshold['naive_first_hit'])
        np.testing.assert_array_equal(np.bincount(labels, minlength=11)[1:], threshold['distribution_n1_to_n10'])
        equal(threshold['mean_nstar'], labels.mean())
        equal(threshold['median_nstar'], np.median(labels))
        equal(threshold['theoretical_action_nfe_reduction'], (10-labels).mean()/10)
        equal(threshold['rho'], rho(signals, labels))
        centered_signal, centered_label = signals.copy(), labels.astype(float)
        for task in set(tasks):
            mask = tasks == task
            centered_signal[mask] -= signals[mask].mean()
            centered_label[mask] -= labels[mask].mean()
        equal(threshold['task_demeaned_rho'], rho(centered_signal, centered_label))
        for rows, kind in [(threshold['per_task'], 'task'), (threshold['bins'], 'bin'),
                           (threshold['task_bins'], 'task-bin')]:
            for record in rows:
                mask = np.ones(len(entries), dtype=bool)
                if 'task' in kind:
                    mask &= tasks == record['task']
                if 'bin' in kind:
                    mask &= bins == record['bin']-1
                selected = labels[mask]
                assert record['states'] == len(selected)
                np.testing.assert_array_equal(record['distribution_n1_to_n10'],
                                               np.bincount(selected, minlength=11)[1:])
                equal(record['mean_nstar'], selected.mean() if len(selected) else None)
                equal(record['median_nstar'], np.median(selected) if len(selected) else None)
                equal(record['rho'], rho(signals[mask], selected))
        values = [r['rho'] for r in threshold['per_task'] if r['rho'] is not None]
        assert threshold['signs']['positive'] == sum(r > 0 for r in values)
        assert threshold['signs']['negative'] == sum(r < 0 for r in values)
        for record in threshold['same_bin_task_comparison']:
            means = [r['mean_nstar'] for r in threshold['task_bins']
                     if r['bin'] == record['bin'] and r['states'] >= 3]
            equal(record['task_mean_spread'], max(means)-min(means))
        if threshold['primary']:
            per_task_rhos = values
    differences = np.diff(errors.astype(float), axis=1)
    assert summary['nonmonotonicity']['strict']['curves'] == int(np.any(differences > 0, axis=1).sum())
    assert summary['nonmonotonicity']['above_1e-6']['curves'] == int(np.any(differences > 1e-6, axis=1).sum())
    for i, record in enumerate(summary['per_n_errors']):
        equal(record['mean'], errors[:, i].astype(float).mean())
        equal(record['median'], np.median(errors[:, i].astype(float)))
    with (ROOT / 'verified_analysis_v1/error_curves.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 772
    for i, row in enumerate(rows):
        for n in range(1, 11):
            assert float(row[f'e_N{n}']) == float(errors[i, n-1])
        for threshold in summary['thresholds']:
            assert int(row[f'nstar_delta{threshold["delta"]}']) == threshold['nstar'][i]
    audit = dict(independent_review_complete=True, measured_states=772, tasks=28, episodes=84,
        all_7720_action_errors_checked=True, all_3088_labels_checked=True,
        frozen_signal_values_checked=True, all_task_and_bin_statistics_checked=True,
        raw_error_csv_checked=True, local_summary_identical_to_worker=True,
        primary_per_task_rho_quartiles=np.quantile(per_task_rhos, [.25, .5, .75]).tolist(),
        scientific_verdict='PARTIAL',
        interpretation='Useful cross-task ranking association, but task-dependent and not a calibrated allocator')
    (ROOT / 'INDEPENDENT_REVIEW.json').write_text(json.dumps(audit, indent=2, allow_nan=False)+'\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
