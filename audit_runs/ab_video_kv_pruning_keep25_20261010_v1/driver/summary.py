"""Summarize real per-state results; task bootstrap is conditional on reused tasks."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

METRICS = ('h32_rmse', 'e10_rmse', 'e10_max_abs', 'gripper_max_abs', 'e10_gripper_max_abs')
GATE = {'low_p90_e10_rmse': .005, 'low_worst_e10_rmse': .01,
        'low_worst_e10_gripper_max_abs': .05, 'large_p90_e10_rmse': .02,
        'large_worst_e10_rmse': .05, 'large_worst_e10_gripper_max_abs': .2}


def describe(rows):
    return {name: {'mean': float(np.mean(x)), 'median': float(np.median(x)),
                   'p90': float(np.quantile(x, .9)), 'worst': float(np.max(x))}
            for name in METRICS for x in [[float(r[name]) for r in rows]]}


def summarize(rows, keep):
    selected = [r for r in rows if r['keep'] == keep]
    expected_methods = {'Full', 'Random', 'A_shared', 'A', 'B_shared', 'B'}
    assert {r['method'] for r in selected} == expected_methods
    assert len(selected) == len({(r['method'], r['state_id']) for r in selected}) == 432
    state_sets = [{r['state_id'] for r in selected if r['method'] == method} for method in expected_methods]
    assert all(len(ids) == 72 and ids == state_sets[0] for ids in state_sets)
    groups = defaultdict(list)
    for row in selected:
        groups[row['method'], row['suite'], row['task']].append(row)
    by_method = {method: describe([r for r in selected if r['method'] == method]) for method in sorted({r['method'] for r in selected})}
    by_task = [{'method': method, 'suite': suite, 'task': task, 'states': len(group), 'metrics': describe(group)}
               for (method, suite, task), group in sorted(groups.items())]
    paired = []
    contrasts = [('A', 'B'), ('A', 'A_shared'), ('B', 'B_shared'),
                 ('A', 'Random'), ('B', 'Random'), ('A', 'Full'), ('B', 'Full')]
    tasks = sorted({(r['suite'], r['task']) for r in selected})
    rng = np.random.default_rng(20261010)
    draws = rng.integers(0, len(tasks), size=(2000, len(tasks)))
    for left, right in contrasts:
        for metric in METRICS:
            differences = []
            for suite, task in tasks:
                a = {r['state_id']: float(r[metric]) for r in groups[left, suite, task]}
                b = {r['state_id']: float(r[metric]) for r in groups[right, suite, task]}
                assert a and set(a) == set(b)
                differences.append(np.mean([a[s] - b[s] for s in sorted(a)]))
            differences = np.array(differences)
            lo, hi = np.quantile(differences[draws].mean(axis=1), [.025, .975])
            paired.append({'left': left, 'right': right, 'metric': metric,
                           'mean_paired_difference': float(differences.mean()),
                           'task_bootstrap_95_low': float(lo), 'task_bootstrap_95_high': float(hi),
                           'task_differences': differences.tolist(), 'tasks': tasks})
    return {'keep': keep, 'video_tokens': 98, 'action_tokens': 32,
            'mixed_connections_retained_fraction': (keep + 32) / 130,
            'split': 'reused episode holdout; episodes 1 and 2; not new states or unseen tasks',
            'by_method': by_method, 'by_task': by_task, 'paired': paired,
            'bootstrap_caveat': 'Task-group resampling of 12 reused tasks; no IID state confidence claim or independent external validation.'}


def next_keep(primary):
    diagnostics = {method: {name: primary['by_method'][method][name] for name in ('e10_rmse', 'e10_gripper_max_abs')} for method in ('A', 'B')}
    def low(d):
        return (d['e10_rmse']['p90'] <= GATE['low_p90_e10_rmse'] and
                d['e10_rmse']['worst'] <= GATE['low_worst_e10_rmse'] and
                d['e10_gripper_max_abs']['worst'] <= GATE['low_worst_e10_gripper_max_abs'])
    def large(d):
        return (d['e10_rmse']['p90'] > GATE['large_p90_e10_rmse'] or
                d['e10_rmse']['worst'] > GATE['large_worst_e10_rmse'] or
                d['e10_gripper_max_abs']['worst'] > GATE['large_worst_e10_gripper_max_abs'])
    chosen = 25 if all(low(d) for d in diagnostics.values()) else 74 if any(large(d) for d in diagnostics.values()) else None
    return {'next_keep': chosen, 'thresholds': GATE, 'observed': diagnostics,
            'interpretation': 'Prespecified pilot fidelity gate in normalized action units, not task-success-safe thresholds. Secondary retention is adaptive on reused holdout outcomes.'}


def write_report(output, summaries):
    lines = ['# LIBERO A/B Video-KV pruning pilot', '',
             'Real FastWAM frozen-state inference. keep49 reuses completed job pt-f2wtjydi; keep25 is the explicitly requested additional run, not an independent preregistered confirmation. Calibration: episode 0 (36 states). Evaluation: reused episode holdout, episodes 1–2 (72 states); no new-task or closed-loop claim.', '',
             'All errors are against plain full eager actions in normalized action coordinates. Full selector null checks and real-QKV oracle checks are reported separately from pruning errors.', '']
    for index, result in enumerate(summaries):
        lines += [f"## keep={result['keep']} / 98 Video keys ({'primary' if index == 0 else 'user-requested extension'})", '',
                  '| Method | H32 mean RMSE | E10 median RMSE | E10 P90 RMSE | Worst E10 RMSE | Worst E10 gripper max abs |',
                  '|---|---:|---:|---:|---:|---:|']
        for method in ('Full', 'Random', 'A_shared', 'A', 'B_shared', 'B'):
            d = result['by_method'][method]
            lines.append(f"| {method} | {d['h32_rmse']['mean']:.6g} | {d['e10_rmse']['median']:.6g} | {d['e10_rmse']['p90']:.6g} | {d['e10_rmse']['worst']:.6g} | {d['e10_gripper_max_abs']['worst']:.6g} |")
        lines += ['', 'Task-specific tails and paired task-bootstrap differences are in `summary.json`; low median error alone is insufficient.', '']
    lines += ['## Scope and controls', '',
              'No training, Video-DiT prefill pruning, camera routing, live-query token selection, RoboTwin, rollouts or custom sparse kernels. Selection/gather/attention timings are synchronized eager diagnostics after warmup; key-count reduction is not wall-clock speedup.', '',
              'The supplied unit tests use synthetic CPU tensors. They validate implementation arithmetic only; all numbers in the table above come from the saved LIBERO observations, noise, checkpoint and scheduler.', '',
              'See `FAILURES.md`, `null_controls.csv`, `real_qkv_controls.json`, `selection_cost.csv`, prototype metadata and `SOURCE_MANIFEST.json` for audit evidence.']
    (Path(output) / 'REPORT.md').write_text('\n'.join(lines) + '\n')
