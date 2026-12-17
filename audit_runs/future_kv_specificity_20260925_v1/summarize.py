"""Fixed-score reporting. Missing B is always conspicuous, never dropped silently."""
import argparse

import numpy as np

from common import (ASSIGNMENT_SEEDS, HERE, PREVIOUS, RAW, SCORES_SHA, catalog,
                    module, read, save, sha, wrong_donors)

FIELDS = ('rho_k4', 'task_demeaned_rho_k4', 'rho_full16', 'task_demeaned_rho_full16',
          'reliable_auroc', 'reliable_ap', 'stale_auroc', 'stale_ap')


def distribution(values):
    x = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(x):
        return dict(mean=None, std=None, min=None, max=None, q025=None, q975=None, defined=0)
    return dict(mean=float(x.mean()), std=float(x.std(ddof=1)) if len(x) > 1 else 0.,
                min=float(x.min()), max=float(x.max()), q025=float(np.quantile(x, .025)),
                q975=float(np.quantile(x, .975)), defined=len(x))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cpu', default=str(HERE / 'cpu_v1'))
    args = parser.parse_args()
    from pathlib import Path
    root = Path(args.cpu)
    complete = read(root / 'CPU_COMPLETE.json')
    cat = catalog()
    tr = cat['transitions']
    n = len(tr)
    tasks = np.array([f"{t['key'][0]}/task{t['key'][1]}" for t in tr])
    episodes = np.array([t['key'][2] for t in tr])
    k4 = np.array([t['k4_rmse'] for t in tr])
    full = np.array([t['full16_rmse'] for t in tr])
    stats = module('fixed_stats', PREVIOUS / 'frozen_v2/analysis.py')
    independent = module('independent_stats', PREVIOUS / 'recheck.py')
    assert sha(RAW / 'scores.npz') == SCORES_SHA
    with np.load(RAW / 'scores.npz', allow_pickle=False) as data:
        assert data['transition_keys'].tolist() == [str(t['key']) for t in tr]
        expected_a = data['scores'][:, :, 19, 1, 1].copy()
    a_seeds = np.empty((n, 4))
    b = np.full(n, np.nan)
    c = np.empty((len(ASSIGNMENT_SEEDS), n))
    donors = np.stack([wrong_donors(tasks, episodes, s) for s in ASSIGNMENT_SEEDS])
    covered = []
    for item in complete['shards']:
        path = root / item['file']
        assert sha(path) == item['sha256']
        meta = read(path)
        p = path.with_suffix('.npz')
        assert sha(p) == meta['scores_sha256']
        with np.load(p, allow_pickle=False) as data:
            idx, pairwise = data['indices'], data['pairwise']
            assert idx.tolist() == meta['indices']
            assert np.all(tasks[idx] == meta['task'])
            a_seeds[idx] = pairwise[np.arange(len(idx)), :, np.arange(len(idx))]
            b[idx] = data['B']
            lookup = {int(g): i for i, g in enumerate(idx)}
            for si in range(len(ASSIGNMENT_SEEDS)):
                local_donors = np.array([lookup[int(g)] for g in donors[si, idx]])
                c[si, idx] = pairwise[local_donors, :, np.arange(len(idx))].mean(axis=1)
        covered.extend(idx.tolist())
    assert sorted(covered) == list(range(n))
    assert np.allclose(a_seeds, expected_a, atol=2e-12, rtol=2e-10)
    a = a_seeds.mean(axis=1)
    assert np.all(tasks[donors] == tasks) and np.all(episodes[donors] != episodes)
    assert np.all(donors != np.arange(n))
    available = np.isfinite(b)
    assert available.sum() == 336

    def measured(signal, mask):
        x, y, z, t = signal[mask], k4[mask], full[mask], tasks[mask]
        row = stats.describe(x, y, z, t)
        ref = independent.metrics(x, y, z, t)
        for field, value in ref.items():
            independent.close(value, row[field])
        signs = dict(positive=0, negative=0, zero=0, undefined=0)
        per = {}
        for task in sorted(set(t)):
            m = t == task
            sub = stats.describe(x[m], y[m], z[m], t[m])
            ref = independent.metrics(x[m], y[m], z[m], t[m])
            for field, value in ref.items():
                independent.close(value, sub[field])
            r = sub['rho_k4']
            signs['undefined' if r is None else 'positive' if r > 0 else 'negative' if r < 0 else 'zero'] += 1
            per[task] = sub
        return dict(**row, task_signs=signs, per_task=per)

    def randomized(mask):
        rows = [dict(assignment_seed=seed, **measured(x, mask)) for seed, x in zip(ASSIGNMENT_SEEDS, c)]
        return dict(assignments=rows, metrics={f: distribution([r[f] for r in rows]) for f in FIELDS},
                    task_signs={s: distribution([r['task_signs'][s] for r in rows])
                                for s in ('positive', 'negative', 'zero', 'undefined')},
                    per_task={task: {f: distribution([r['per_task'][task][f] for r in rows]) for f in FIELDS}
                              for task in sorted(set(tasks[mask]))})

    all_rows = np.ones(n, dtype=bool)
    result = dict(status='PARTIAL_DATA_NOT_A_SPECIFICITY_VERDICT', fixed_signal='l19/V/relative_l2',
                  transitions=372, B_available=336, B_missing=36, full_audit_complete=False,
                  A=measured(a, all_rows), C=randomized(all_rows),
                  matched_336_diagnostic=dict(A=measured(a, available), B=measured(b, available),
                                              C=randomized(available)),
                  assignments='64 seeds 1000..1063; uniform eligible-transition sampling with replacement',
                  same_task_fraction=1., different_episode_fraction=1., environment_steps=0,
                  independent_statistics_verified=True)
    result['A_minus_C'] = {f: distribution([result['A'][f] - r[f] for r in result['C']['assignments']])
                           for f in FIELDS}
    sub = result['matched_336_diagnostic']
    sub['A_minus_B'] = {f: sub['A'][f] - sub['B'][f] for f in FIELDS}
    np.savez(root / 'fixed_scores.npz', A=a, A_seeds=a_seeds, B_partial=b, C=c,
             donors=donors, assignment_seeds=ASSIGNMENT_SEEDS,
             transition_keys=np.array([str(t['key']) for t in tr]))
    result['scores_sha256'] = sha(root / 'fixed_scores.npz')
    result['cpu_manifest_sha256'] = sha(root / 'CPU_COMPLETE.json')
    result['report_code_sha256'] = sha(__file__)
    save(root / 'PARTIAL_SUMMARY.json', result)

    columns = ('rho_k4', 'task_demeaned_rho_k4', 'reliable_auroc', 'reliable_ap')
    def line(name, row, random=False):
        vals = [f"{row[f]['mean']:.6f} ± {row[f]['std']:.6f}" if random else f'{row[f]:.6f}' for f in columns]
        return '| ' + ' | '.join([name, *vals]) + ' |'
    lines = ['# Future-KV specificity — preliminary CPU results', '',
             '**Not a final specificity verdict: 36 initial current caches are still missing.**', '',
             'Fixed layer19/V/relative-L2; no layer reselection, environment rerun or classifier.',
             'A/C average four scalar noise-seed distances. C metrics are mean ± sample SD over',
             '64 same-task, different-episode assignments, with replacement. SD is not a population CI.', '',
             '## Full frozen cohort (372 transitions)', '',
             '| Signal | K4 rho | Task-demeaned rho | Reliable AUROC | Reliable AP |',
             '|---|---:|---:|---:|---:|', line('A Future→Real', result['A']),
             '| B Current→Real | Pending 36 caches | Pending | Pending | Pending |',
             line('C Wrong Future→Real', result['C']['metrics'], True), '',
             '## Diagnostic only: identical available subset (336 transitions)', '',
             'This excludes one episode-initial transition per episode and cannot replace the full-cohort result.', '',
             '| Signal | K4 rho | Task-demeaned rho | Reliable AUROC | Reliable AP |',
             '|---|---:|---:|---:|---:|', line('A Future→Real', sub['A']),
             line('B Current→Real', sub['B']), line('C Wrong Future→Real', sub['C']['metrics'], True), '',
             'Full16, both class AP/AUROC, per-task metrics/signs, all assignment outcomes and A-control',
             'differences are in `PARTIAL_SUMMARY.json`; exact donor identities are in `fixed_scores.npz`.',
             'All reported metrics were recomputed by the separate independent statistics implementation.',
             'Final interpretation awaits complete B and GPU replay equivalence checks.', '']
    (root / 'PARTIAL_RESULTS.md').write_text('\n'.join(lines))
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
