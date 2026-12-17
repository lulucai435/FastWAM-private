"""Merge raw state attempts, summarize, document, and make required plots."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from local_integration_error_core import ATOL, RATIOS, RTOL
from summarize_local_integration_error import summarize, truth


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def optional_float(value):
    return None if value in (None, '') else float(value)


def write_readme(output, rows, convergence):
    by_rho = list(csv.DictReader((output / 'audit_by_rho.csv').open()))
    lookup = {row['rho']: row for row in by_rho}
    focus = [lookup.get('1.0'), lookup.get('2.0')]
    fars = [optional_float(row['far_resolved']) if row else None for row in focus]
    if any(value is not None and value >= .15 for value in fars):
        screening = '**No-Go aggregate screen:** FAR is at least 15% for rho=1 or rho=2.'
    elif all(value is not None and value < .05 for value in fars):
        screening = ('**Strong-Go aggregate gate passed:** resolved-reference FAR is below 5% for '
                     'rho=1 and rho=2. Confirm task/suite drift and tail severity before Phase 2.')
    else:
        screening = ('**Weak / Investigate aggregate screen:** rho=1 and rho=2 do not meet either '
                     'the strong-go or explicit no-go aggregate FAR gate.')
    table = ['| rho | candidates | resolved | accepted (resolved) | FAR | P95 under | P99 under |',
             '|---:|---:|---:|---:|---:|---:|---:|']
    for row in by_rho:
        def show(key):
            value = row.get(key, '')
            return value if value != '' else 'NA'
        table.append(f"| {row['rho']} | {show('candidates')} | {show('resolved_candidates')} | "
                     f"{show('accepted_reference_resolved')} | {show('far_resolved')} | "
                     f"{show('under_ratio_p95')} | {show('under_ratio_p99')} |")
    resolved = sum(truth(row['reference_resolved']) for row in rows)
    table_text = '\n'.join(table)
    text = f"""# Fast-WAM Local Integration Error Audit

This is an offline numerical audit of whether already-computed consecutive Action-DiT
velocities predict the local error of a future Euler step. It performs no training,
allocator fitting, N-star/d29 use, environment rollout, or adaptive control. The
estimator itself makes zero extra Action-DiT calls.

## Fixed protocol

- States: {len({row['state_id'] for row in rows})} across {len({row['task'] for row in rows})} tasks and {len({row['suite'] for row in rows})} suites.
- Tolerances: `atol={ATOL}`, `rtol={RTOL}` for every task and action component.
- Candidate ratios: {', '.join(str(value) for value in RATIOS)}, plus jump-to-end; overshooting candidates are clipped at sigma=0 and retained with a clipped flag.
- Local references: independent Euler integrations with 50, 100, and 200 subdivisions, each starting from the exact same anchor state.
- A candidate is reference-resolved only when its 100-vs-200 WRMS difference is at most 10% of its measured candidate error.
- Dense trajectories store sigma, state, and evaluated left-endpoint velocity for all 72 states.

## Predictive horizon

{table_text}

Resolved candidates: {resolved}/{len(rows)}. FAR is `false accepts / estimator-accepted`
using only reference-resolved candidates. The summary also reports worst-case lower and
upper FAR proxies when accepted candidates have unresolved references.

{screening}

This is an aggregate screen, not permission to skip the per-task, per-suite, sigma-region,
underestimation-tail, and arm/gripper diagnostics in the accompanying CSV files.

## Files

- `audit_samples.csv`: one row per state × anchor × requested candidate.
- `audit_summary.csv`, `audit_by_rho.csv`, `audit_by_sigma.csv`, `audit_by_task.csv`, and `audit_by_suite.csv`: pooled and grouped diagnostics.
- `reference_convergence.csv`: full-interval 50/100/200 endpoint convergence and NFE accounting per state.
- `plots/`: the five requested diagnostic figures.
- `VERIFICATION.json`: generated only after all saved trajectories and output contracts pass independent verification.

The reference convergence table contains {len(convergence)} states. Policy weights and
conditioning are frozen; every integration for a state reuses its observation,
proprioception, language conditioning, checkpoint, and initial Gaussian noise.
"""
    (output / 'README.md').write_text(text)


def make_plots(output, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    resolved = [row for row in rows if truth(row['reference_resolved'])]
    if not resolved:
        raise ValueError('No reference-resolved samples; plots and FAR are undefined')
    plots = output / 'plots'
    plots.mkdir(exist_ok=True)
    est = np.array([float(row['est_error']) for row in resolved])
    actual = np.array([float(row['true_error']) for row in resolved])
    floor = 1e-8
    fig, ax = plt.subplots()
    ax.scatter(np.maximum(est, floor), np.maximum(actual, floor), s=4, alpha=.25)
    limits = [floor, max(est.max(), actual.max(), floor)]
    ax.plot(limits, limits, 'k--')
    ax.set(xscale='log', yscale='log', xlabel='estimated WRMS', ylabel='true WRMS')
    fig.tight_layout();fig.savefig(plots / 'estimated_vs_true_loglog.png', dpi=170);plt.close(fig)
    by = list(csv.DictReader((output / 'audit_by_rho.csv').open()))
    labels = [row['rho'] for row in by]
    for field, name, ylabel in [('far_resolved', 'far_by_rho.png', 'FAR'),
                                ('under_ratio_p95', 'underestimation_by_rho.png', 'P95 underestimation')]:
        fig, ax = plt.subplots()
        ax.plot(labels, [optional_float(row[field]) if row[field] else np.nan for row in by], 'o-')
        ax.set(xlabel='rho', ylabel=ylabel)
        fig.tight_layout();fig.savefig(plots / name, dpi=170);plt.close(fig)
    sigma = list(csv.DictReader((output / 'audit_by_sigma.csv').open()))
    regions = sorted({row['sigma_region'] for row in sigma})
    fig, ax = plt.subplots()
    for rho in labels:
        values = []
        for region in regions:
            match = next(row for row in sigma if row['rho'] == rho and row['sigma_region'] == region)
            values.append(optional_float(match['far_resolved']) if match['far_resolved'] else np.nan)
        ax.plot(regions, values, 'o-', label=rho)
    ax.legend();ax.set(xlabel='sigma region', ylabel='FAR');ax.tick_params(axis='x', rotation=25)
    fig.tight_layout();fig.savefig(plots / 'far_by_sigma.png', dpi=170);plt.close(fig)
    jump = [row for row in resolved if row['rho'] == 'jump-to-end']
    fig, ax = plt.subplots()
    ax.scatter([float(row['est_error']) for row in jump], [float(row['true_error']) for row in jump], s=5, alpha=.3)
    ax.set(xlabel='jump estimated', ylabel='jump true')
    fig.tight_layout();fig.savefig(plots / 'jump_estimated_vs_true.png', dpi=170);plt.close(fig)
    return len(resolved)


def finalize(raw, output):
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite final audit: {output}')
    samples = []
    convergence = []
    for path in sorted((raw / 'states').glob('*/state.json')):
        record = json.loads(path.read_text())
        samples.extend(record['samples'])
        convergence.append(record['state'] | record['full_convergence'] |
                           {'field_invocations': record['field_invocations'],
                            'logical_action_nfe': record['logical_action_nfe'],
                            'estimator_extra_nfe': record['estimator_extra_nfe']})
    if len(convergence) != 72 or len(samples) != 72 * 9 * 6:
        raise ValueError(f'Expected 72 states / 3888 samples, got {len(convergence)} / {len(samples)}')
    output.mkdir(parents=True)
    write_csv(output / 'audit_samples.csv', samples)
    write_csv(output / 'reference_convergence.csv', convergence)
    summarize(output)
    resolved = make_plots(output, samples)
    write_readme(output, samples, convergence)
    result = {'states': len(convergence), 'samples': len(samples), 'resolved': resolved}
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    finalize(args.raw, args.output)


if __name__ == '__main__':
    main()
