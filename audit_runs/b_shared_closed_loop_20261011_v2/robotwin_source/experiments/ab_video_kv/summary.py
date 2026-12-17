"""Summarize real per-state results; task bootstrap is conditional on reused tasks."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

METRICS = ('h32_rmse', 'gripper_max_abs', 'e10_rmse', 'e10_max_abs', 'e10_gripper_max_abs', 'e10_left_gripper_max_abs', 'e10_right_gripper_max_abs', 'e10_left_arm_rmse', 'e10_right_arm_rmse', 'e24_rmse', 'e24_max_abs', 'e24_gripper_max_abs', 'e24_left_gripper_max_abs', 'e24_right_gripper_max_abs', 'e24_left_arm_rmse', 'e24_right_arm_rmse')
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
    return {'keep': keep, 'video_tokens': 120, 'action_tokens': 32,
            'mixed_connections_retained_fraction': (keep + 32) / 152,
            'split': 'reused episode holdout; second and third selected episodes per task; not new states or unseen tasks',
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
    lines = ['# RoboTwin A/B Video-KV pruning', '',
             'Real frozen-state inference, H32/N10. E24 is the native executed prefix; E10 is retained for comparison with LIBERO. Errors are normalized model actions against plain eager full.', '',
             'Calibration uses the first selected episode per task (36 states); confirmation uses the other two existing episodes (72 states). Reused episode holdout, not new states or tasks. RoboTwin-specific prototypes were frozen before testing.', '']
    for result in summaries:
        lines += [f"## keep={result['keep']}/120 Video keys", '',
                  '| Method | H32 mean RMSE | E10 median RMSE | E24 median RMSE | E24 P90 RMSE | Worst E24 RMSE | Worst E24 gripper max abs |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for method in ('Full', 'Random', 'A_shared', 'A', 'B_shared', 'B'):
            d = result['by_method'][method]
            lines.append(f"| {method} | {d['h32_rmse']['mean']:.6g} | {d['e10_rmse']['median']:.6g} | {d['e24_rmse']['median']:.6g} | {d['e24_rmse']['p90']:.6g} | {d['e24_rmse']['worst']:.6g} | {d['e24_gripper_max_abs']['worst']:.6g} |")
        lines += ['']
    lines += ['Both fixed budgets (50% and25%) run completely, with no outcome-based budget gate. Task summaries, left/right arm/gripper metrics and task-group bootstrap are in summary.json. No IID-state confidence claim.', '',
              'No training, camera routing, Video prefill pruning, current-query token selection, compiled inference, environment rollouts, SR or sparse kernels. Key-count reduction is not wall-clock speedup; selection/gather/attention timings are eager synchronized diagnostics on one warmed state.', '',
              'The six supplied synthetic CPU unit tests run on the SCO worker and are implementation checks only. Table values above are actual RoboTwin checkpoint outputs on saved observations and noise.', '',
              'See PROTOCOL.md, SOURCE_MANIFEST.json, calibration_query_prototypes.metadata.json, null_controls.csv, real_qkv_controls.json, runtime_shapes.json, selection_cost.csv and FAILURES.md for audit evidence.']
    (Path(output) / 'REPORT.md').write_text('\n'.join(lines) + '\n')
