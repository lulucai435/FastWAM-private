"""Schedule-independent fixed analysis. No fitting, candidate selection or sign flip."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from definitions import NS, DELTAS, oracle_labels, signal_bins, nonmonotonicity


def manual_rank(values):
    """Independent average-tie ranks for checking scipy's correlation."""
    order = np.argsort(values, kind='stable')
    rank = np.empty(len(order), dtype=np.float64)
    low = 0
    while low < len(order):
        high = low + 1
        while high < len(order) and values[order[high]] == values[order[low]]:
            high += 1
        rank[order[low:high]] = (low + 1 + high) / 2.
        low = high
    return rank


def correlation(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Invalid correlation vectors')
    if len(a) < 3:
        return dict(rho=None, reason='fewer_than_3')
    if np.unique(a).size < 2 or np.unique(b).size < 2:
        return dict(rho=None, reason='constant_signal_or_nstar')
    scipy = float(spearmanr(a, b).statistic)
    x, y = manual_rank(a), manual_rank(b)
    x -= x.mean()
    y -= y.mean()
    independent = float(x @ y / np.sqrt((x @ x) * (y @ y)))
    np.testing.assert_allclose(scipy, independent, rtol=2e-10, atol=2e-12)
    return dict(rho=scipy, reason=None)


def demean(values, tasks):
    out = np.asarray(values, dtype=np.float64).copy()
    for task in np.unique(tasks):
        where = tasks == task
        out[where] -= out[where].mean()
    return out


def describe(signal, nstar, tasks):
    signal, nstar, tasks = np.asarray(signal), np.asarray(nstar), np.asarray(tasks)
    if not (signal.shape == nstar.shape == tasks.shape) or signal.ndim != 1:
        raise ValueError('Mismatched state vectors')
    if not np.isfinite(nstar).all() or not np.isin(nstar, NS).all():
        raise ValueError('Nstar must be an integer in1..10')
    counts = [int(np.sum(nstar == n)) for n in NS]
    rho = correlation(signal, nstar)
    within = correlation(demean(signal, tasks), demean(nstar, tasks))
    mean = float(nstar.mean()) if len(nstar) else None
    # Independent histogram identity checks the reported mean and NFE bound.
    if len(nstar):
        np.testing.assert_allclose(mean, sum(n * c for n, c in zip(NS, counts)) / len(nstar))
    return dict(states=len(nstar), distribution_n1_to_n10=counts,
        fraction_n1_to_n10=[c / len(nstar) for c in counts] if len(nstar) else [None] * 10,
        mean_nstar=mean, median_nstar=float(np.median(nstar)) if len(nstar) else None,
        q1_nstar=float(np.quantile(nstar, .25)) if len(nstar) else None,
        q3_nstar=float(np.quantile(nstar, .75)) if len(nstar) else None,
        theoretical_action_nfe_reduction=1 - mean / 10 if mean is not None else None,
        signal_min=float(signal.min()) if len(signal) else None,
        signal_max=float(signal.max()) if len(signal) else None,
        rho=rho['rho'], rho_undefined_reason=rho['reason'],
        task_demeaned_rho=within['rho'], task_demeaned_undefined_reason=within['reason'])


def task_signs(rows):
    values = [r['rho'] for r in rows if r['rho'] is not None]
    counts = dict(positive=sum(v > 0 for v in values), negative=sum(v < 0 for v in values),
        zero=sum(v == 0 for v in values), undefined=len(rows) - len(values))
    return dict(**counts, positive_fraction_all=counts['positive'] / len(rows) if rows else None,
        positive_fraction_defined=counts['positive'] / len(values) if values else None)


def summarize(entries, errors, frozen_edges=None, min_task_bin_states=3):
    errors = np.asarray(errors, dtype=np.float64)
    if errors.shape != (len(entries), 10) or not len(entries):
        raise ValueError('Require a complete nonempty state-by-ten error matrix')
    signal = np.array([r['signal'] for r in entries], dtype=np.float64)
    tasks = np.array([f"{r['key'][0]}/task{r['key'][1]}" for r in entries])
    keys = [tuple(r['key']) for r in entries]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate states')
    computed_edges, bins = signal_bins(signal)
    if frozen_edges is not None:
        np.testing.assert_array_equal(computed_edges, frozen_edges)
    if all('signal_bin' in r for r in entries):
        np.testing.assert_array_equal(bins, [r['signal_bin'] for r in entries])
    unique_tasks = sorted(set(tasks))
    result = dict(states=len(entries), tasks=len(unique_tasks), primary_delta=.01,
        signal_bin_edges=computed_edges.tolist(),
        signal_bin_policy='five pooled signal-only quintiles, ties assigned right; fixed across all deltas/tasks',
        nonmonotonicity=nonmonotonicity(errors), thresholds=[], per_n_errors=[])
    for index, n in enumerate(NS):
        values = errors[:, index]
        result['per_n_errors'].append(dict(N=n, mean=float(values.mean()), median=float(np.median(values)),
            p10=float(np.quantile(values, .1)), p90=float(np.quantile(values, .9)),
            minimum=float(values.min()), maximum=float(values.max()),
            pass_fraction_by_delta={str(d): float((values < d).mean()) for d in DELTAS}))
    for delta in DELTAS:
        nstar, first_hit = oracle_labels(errors, delta)
        # Nested-loop check does not use a suffix maximum or argmax.
        independent = [next(n for n in NS if all(e < delta for e in row[n-1:])) for row in errors]
        np.testing.assert_array_equal(nstar, independent)
        per_task = []
        for task in unique_tasks:
            where = tasks == task
            per_task.append(dict(task=task, **describe(signal[where], nstar[where], tasks[where])))
        bin_rows, task_bin_rows, comparisons = [], [], []
        for index in range(5):
            where = bins == index
            bin_rows.append(dict(bin=index + 1,
                lower_edge=None if index == 0 else float(computed_edges[index-1]),
                upper_edge=None if index == 4 else float(computed_edges[index]),
                **describe(signal[where], nstar[where], tasks[where])))
            cells = []
            for task in unique_tasks:
                cell = where & (tasks == task)
                row = dict(bin=index + 1, task=task, **describe(signal[cell], nstar[cell], tasks[cell]))
                task_bin_rows.append(row)  # Keep even empty cells.
                if row['states'] >= min_task_bin_states:
                    cells.append(row)
            means = [r['mean_nstar'] for r in cells]
            medians = [r['median_nstar'] for r in cells]
            comparisons.append(dict(bin=index + 1, min_states_per_task=min_task_bin_states,
                eligible_tasks=len(cells), task_names=[r['task'] for r in cells],
                task_mean_min=min(means) if means else None,
                task_mean_max=max(means) if means else None,
                task_mean_spread=max(means) - min(means) if len(means) >= 2 else None,
                task_median_min=min(medians) if medians else None,
                task_median_max=max(medians) if medians else None,
                task_median_spread=max(medians) - min(medians) if len(medians) >= 2 else None,
                interpretation='Same pooled interval, not identical signal values or a causal task effect'))
        gap = nstar - first_hit
        assert (gap >= 0).all()
        result['thresholds'].append(dict(delta=delta, primary=delta == .01,
            **describe(signal, nstar, tasks), per_task=per_task, signs=task_signs(per_task),
            bins=bin_rows, task_bins=task_bin_rows, same_bin_task_comparison=comparisons,
            conservative_vs_first_hit=dict(affected_states=int((gap > 0).sum()),
                affected_fraction=float((gap > 0).mean()), mean_extra_steps=float(gap.mean()),
                max_extra_steps=int(gap.max())),
            nstar=nstar.tolist(), naive_first_hit=first_hit.tolist()))
    return result


def render(result, schedule_description='Awaiting schedule confirmation; not experiment results'):
    def f(value):
        return 'NA' if value is None else f'{value:.6f}'
    def hist(row):
        return ', '.join(map(str, row['distribution_n1_to_n10']))
    primary = next(row for row in result['thresholds'] if row['primary'])
    lines = ['# Prior-guided compute sweep', '',
        'Single-scalar compute allocation: PENDING SCIENTIFIC REVIEW (not a verdict).', '',
        '## Prior injection and execution', '',
        'H32 / E16; old normalized full-policy tail p=previous[16:32]. For each N=1,...,10, '
        'u=N/10 and x[:16]=(1-u)*p+u*epsilon[:16], while x[16:32]=epsilon[16:32]. '
        'A position mask preserves the unscaled noise in the unpaired half. '
        'Each candidate is an independent N-call refinement; N10 is the fresh same-sweep reference.', '',
        schedule_description, '',
        f"States: {result['states']}; tasks: {result['tasks']}. Fixed l19/V/relative-L2, mean of four scalar "
        'distances (seeds71–74), unchanged score sign. No classifier, adaptive policy, environment rerun or feature search.', '',
        'Error is normalized seven-dimensional RMSE(A_N[:16], A_10[:16]). N* is the earliest '
        'N whose entire suffix remains strictly below delta, not the first threshold crossing.', '',
        '## Oracle and signal association', '',
        '| Delta | Mean N* | Median N* | Ideal Action-DiT reduction | Pooled rho | Task-demeaned rho | Positive / negative / zero / undefined tasks |',
        '|---|---:|---:|---:|---:|---:|---|']
    for row in result['thresholds']:
        s = row['signs']
        lines.append(f"| {row['delta']} | {f(row['mean_nstar'])} | {f(row['median_nstar'])} | "
            f"{f(row['theoretical_action_nfe_reduction'])} | {f(row['rho'])} | {f(row['task_demeaned_rho'])} | "
            f"{s['positive']} / {s['negative']} / {s['zero']} / {s['undefined']} |")
    lines += ['', 'Reduction is a fraction relative to 10 Action-DiT calls. It excludes the signal, '
        'prefill and other overhead; the oracle collection itself costs 55 calls per state and is not a speedup.', '',
        '| Delta | Counts at N*=1,2,3,4,5,6,7,8,9,10 |', '|---|---|']
    lines += [f"| {row['delta']} | {hist(row)} |" for row in result['thresholds']]
    lines += ['', '## N=1..10 error curves', '',
        '| N | Mean RMSE | Median | P10 | P90 | Maximum |', '|---|---:|---:|---:|---:|---:|']
    lines += [f"| {r['N']} | {f(r['mean'])} | {f(r['median'])} | {f(r['p10'])} | {f(r['p90'])} | {f(r['maximum'])} |"
              for r in result['per_n_errors']]
    lines += ['', 'All state-level error curves are preserved in `error_curves.csv`.', '',
        '## Signal bins — primary delta=0.01', '',
        '| Bin | Actual signal min/max | States | Counts at N*=1..10 | Mean N* | Median N* |', '|---|---|---:|---|---:|---:|']
    lines += [f"| {r['bin']} | {f(r['signal_min'])} / {f(r['signal_max'])} | {r['states']} | {hist(r)} | "
              f"{f(r['mean_nstar'])} | {f(r['median_nstar'])} |" for r in primary['bins']]
    lines += ['', f"Frozen pooled bin boundaries: {result['signal_bin_edges']}. Equal scores stay together; empty bins remain visible.", '',
        '## Per-task association — primary delta=0.01', '',
        '| Task | States | Mean N* | Median N* | rho | Undefined reason |', '|---|---:|---:|---:|---:|---|']
    lines += [f"| {r['task']} | {r['states']} | {f(r['mean_nstar'])} | {f(r['median_nstar'])} | {f(r['rho'])} | "
              f"{r['rho_undefined_reason'] or ''} |" for r in primary['per_task']]
    lines += ['', '## Task dependence within the same signal ranges', '',
        '| Bin | Tasks with >=3 states | Min/max task mean N* | Spread | Min/max task median N* | Spread |',
        '|---|---:|---|---:|---|---:|']
    lines += [f"| {r['bin']} | {r['eligible_tasks']} | {f(r['task_mean_min'])} / {f(r['task_mean_max'])} | "
        f"{f(r['task_mean_spread'])} | {f(r['task_median_min'])} / {f(r['task_median_max'])} | {f(r['task_median_spread'])} |"
        for r in primary['same_bin_task_comparison']]
    lines += ['', 'All task/bin cells, including empty and small cells, are in `task_bins.csv`. '
        'A shared interval does not imply identical signal values; this is descriptive heterogeneity, '
        'not a causal task effect or a calibrated allocator.', '', '## Non-monotonicity', '']
    nm = result['nonmonotonicity']
    for name in ('strict', 'above_1e-6'):
        r = nm[name]
        lines.append(f"- {name}: {r['curves']}/{result['states']} curves ({f(r['fraction'])}); {r['adjacent_increases']} adjacent rises.")
    jump = nm['max_upward_jump']
    lines += ['', 'Maximum upward RMSE jump per curve: ' + ', '.join(f'{k}={f(v)}' for k, v in jump.items()) + '.', '',
        '| Delta | Conservative label differs from first hit | Mean extra steps | Maximum extra steps |', '|---|---:|---:|---:|']
    for row in result['thresholds']:
        r = row['conservative_vs_first_hit']
        lines.append(f"| {row['delta']} | {r['affected_states']} | {f(r['mean_extra_steps'])} | {r['max_extra_steps']} |")
    lines += ['', 'All secondary-threshold task/bin results are in `SUMMARY.json` and CSV artifacts. '
        'Constant N* produces undefined rho, not evidence of positive association. '
        'The prior comes from the collected full-policy rollout, not a recursively run reduced-compute policy; '
        'offline oracle savings do not establish closed-loop success. Transitions within episodes are dependent. '
        'The final PROMISING / PARTIAL / WEAK verdict requires review of actual measured sweeps.']
    return '\n'.join(lines) + '\n'


def write_outputs(output, entries, errors, result, schedule_description):
    """Called only by the eventual verified collector; raw GPU verification is separate."""
    output = Path(output)
    output.mkdir(exist_ok=False)
    (output / 'SUMMARY.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    (output / 'RESULTS_DRAFT.md').write_text(render(result, schedule_description))

    def csv_write(name, rows):
        with (output / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    curves = []
    for index, (entry, values) in enumerate(zip(entries, errors)):
        row = dict(state=index, key=str(entry['key']), signal=entry['signal'])
        row.update({f'e_N{n}': float(values[n-1]) for n in NS})
        row.update({f'nstar_delta{r["delta"]}': r['nstar'][index] for r in result['thresholds']})
        curves.append(row)
    csv_write('error_curves.csv', curves)
    for name, key in [('per_task.csv', 'per_task'), ('signal_bins.csv', 'bins'), ('task_bins.csv', 'task_bins')]:
        rows = [dict(delta=t['delta'], **r) for t in result['thresholds'] for r in t[key]]
        csv_write(name, rows)
