"""Build the full-cohort numerical table only after the fail-closed recovery merge.

The verdict is deliberately not auto-generated from a numeric threshold. A
reviewed RESULTS.md and requirement-by-requirement completion audit remain due.
"""
import numpy as np

from common import HERE, PREVIOUS, catalog, module, read, save, sha
from summarize import FIELDS


def main():
    cat = catalog()
    cpu = HERE / 'cpu_v1'
    verified = read(cpu / 'CPU_VERIFIED.json')
    assert sha(cpu / 'PARTIAL_SUMMARY.json') == verified['summary_sha256']
    assert sha(cpu / 'fixed_scores.npz') == verified['score_file_sha256']
    partial = read(cpu / 'PARTIAL_SUMMARY.json')
    merged = read(HERE / 'RECOVERY_VERIFIED.json')
    assert merged['transitions'] == 372 and merged['all_B_finite']
    assert sha(HERE / 'complete_B.npz') == merged['complete_B_sha256']
    tr = cat['transitions']
    with np.load(HERE / 'complete_B.npz', allow_pickle=False) as data:
        b = data['B'].copy()
        assert data['transition_keys'].tolist() == [str(t['key']) for t in tr]
    assert b.shape == (372,) and np.isfinite(b).all()
    k4 = np.array([t['k4_rmse'] for t in tr])
    full = np.array([t['full16_rmse'] for t in tr])
    tasks = np.array([f"{t['key'][0]}/task{t['key'][1]}" for t in tr])
    stats = module('full_stats', PREVIOUS / 'frozen_v2/analysis.py')
    independent = module('full_independent', PREVIOUS / 'recheck.py')

    def measured(mask):
        row = stats.describe(b[mask], k4[mask], full[mask], tasks[mask])
        ref = independent.metrics(b[mask], k4[mask], full[mask], tasks[mask])
        for key, value in ref.items():
            independent.close(value, row[key])
        return row

    row = measured(np.ones(372, dtype=bool))
    row['per_task'] = {task: measured(tasks == task) for task in sorted(set(tasks))}
    signs = dict(positive=0, negative=0, zero=0, undefined=0)
    for sub in row['per_task'].values():
        r = sub['rho_k4']
        signs['undefined' if r is None else 'positive' if r > 0 else 'negative' if r < 0 else 'zero'] += 1
    row['task_signs'] = signs
    result = dict(transitions=372, fixed_signal='l19/V/relative_l2', A=partial['A'], B=row, C=partial['C'],
                  A_minus_B={f: partial['A'][f] - row[f] for f in FIELDS},
                  A_minus_C=partial['A_minus_C'],
                  recovery_verification_sha256=sha(HERE / 'RECOVERY_VERIFIED.json'),
                  cpu_verification_sha256=sha(cpu / 'CPU_VERIFIED.json'),
                  numerical_collection_complete=True, scientific_review_complete=False)
    save(HERE / 'FULL_SUMMARY.json', result)
    def n(x):
        return 'NA' if x is None else f'{x:.6f}'
    lines = ['# Future-KV specificity — full-cohort numerical draft', '',
             'All 372 transitions. Fixed l19/V/relative-L2. No layer reselection, environment rerun or classifier.',
             'C: 64 same-task/different-episode assignments, with replacement; mean ± sample SD.',
             'Assignment variability is not a population confidence interval.', '',
             '| Signal | K4 rho | Demeaned rho | Reliable AUROC | Reliable AP |',
             '|---|---:|---:|---:|---:|']
    fields = ('rho_k4', 'task_demeaned_rho_k4', 'reliable_auroc', 'reliable_ap')
    for signal, name in [('A', 'Future→Real'), ('B', 'Current→Real')]:
        lines.append('| ' + ' | '.join([name, *[n(result[signal][f]) for f in fields]]) + ' |')
    lines.append('| ' + ' | '.join(['Wrong Future→Real', *[
        f"{n(result['C']['metrics'][f]['mean'])} ± {n(result['C']['metrics'][f]['std'])}" for f in fields]]) + ' |')
    lines += ['', '## Full16 and stale-class metrics', '',
              '| Signal | Full16 rho | Demeaned full16 rho | Stale AUROC | Stale AP |',
              '|---|---:|---:|---:|---:|']
    fields = ('rho_full16', 'task_demeaned_rho_full16', 'stale_auroc', 'stale_ap')
    for signal in ('A', 'B'):
        lines.append('| ' + ' | '.join([signal, *[n(result[signal][f]) for f in fields]]) + ' |')
    lines.append('| ' + ' | '.join(['C', *[
        f"{n(result['C']['metrics'][f]['mean'])} ± {n(result['C']['metrics'][f]['std'])}" for f in fields]]) + ' |')
    lines += ['', '## Per-task K4 direction', '',
              '| Task | A rho | B rho | C rho mean ± SD |', '|---|---:|---:|---:|']
    for task in sorted(set(tasks)):
        cs = result['C']['per_task'][task]['rho_k4']
        lines.append(f"| {task} | {n(result['A']['per_task'][task]['rho_k4'])} | "
                     f"{n(row['per_task'][task]['rho_k4'])} | {n(cs['mean'])} ± {n(cs['std'])} |")
    lines += ['', 'All metrics, per-task sign counts and A-control differences are in FULL_SUMMARY.json.',
              'Specificity verdict: pending scientific review; this is not the final report.', '']
    (HERE / 'FULL_RESULTS_DRAFT.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
