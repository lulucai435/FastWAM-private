"""CPU-only aggregation contract for the pending matched rollout collection.

This module does not execute policies, submit jobs, or manufacture missing results.
The collector must independently verify artifact hashes before calling summarize.
Recorded structural counters are checked here; their runtime capture needs tests
in the rollout harness. Synthetic unit tests are not policy-sanity evidence.
"""
from collections import Counter
import math

import numpy as np

SUITES = ('libero_10', 'libero_goal', 'libero_object', 'libero_spatial')
METHODS = ('baseline', 'joint')
EXPECTED = {(s, t, e) for s in SUITES for t in range(3) for e in range(3)}
SETTING_KEYS = ('checkpoint_sha256', 'stats_sha256', 'source_sha256',
                'seed', 'action_n', 'action_horizon', 'sigma_shift',
                'execution_horizon', 'simulator', 'video_resolution',
                'num_steps_wait', 'binarize_gripper', 'use_action_ensembler',
                'compiled', 'dtype', 'emulate_precision_casts')
FIRST_INPUT_KEYS = ('observation_sha256', 'proprio_sha256',
                    'conditioning_sha256', 'action_noise_sha256')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def key(row):
    return row['suite'], row['task'], row['episode']


def valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def summarize(records, matched_inputs, expected_settings, *, max_success_count_gap, max_disagreements):
    """Require a complete 36-pair census; thresholds supplied from frozen protocol."""
    require(set(expected_settings) == set(SETTING_KEYS), 'Incomplete expected settings')
    fixed = dict(seed=42, action_n=10, action_horizon=32, sigma_shift=5,
                 num_steps_wait=30, binarize_gripper=True, use_action_ensembler=False,
                 compiled=True, dtype='bfloat16', emulate_precision_casts=False)
    require(all(expected_settings[k] == v for k, v in fixed.items()), 'Changed production setting')
    require(expected_settings['execution_horizon'] in (10, 16), 'Unspecified execution horizon')
    for name in ('checkpoint_sha256', 'stats_sha256', 'source_sha256'):
        require(valid_digest(expected_settings[name]), 'Missing provenance digest')
    for value in (max_success_count_gap, max_disagreements):
        require(type(value) is int and 0 <= value <= 36, 'Invalid sanity criterion')

    require(len(matched_inputs) == 36 and {key(r) for r in matched_inputs} == EXPECTED,
            'Invalid matched input census')
    inputs = {key(row): row for row in matched_inputs}
    require(len(records) == 72, 'Need 72 completed episode records')
    indexed = {m: {} for m in METHODS}
    for row in records:
        method, k = row['method'], key(row)
        require(method in METHODS and k in EXPECTED, 'Unexpected method or episode')
        require(k not in indexed[method], 'Duplicate episode')
        require(row['complete'] is True and type(row['success']) is bool, 'Incomplete episode')
        require(row['termination_reason'] == ('success' if row['success'] else 'max_steps'),
                'Aborted episodes are not task failures')
        require(row['settings'] == expected_settings, 'Mismatched evaluation settings')
        require(row['initial_state'] == inputs[k]['initial_state'] and
                row['instruction'] == inputs[k]['instruction'], 'Mismatched initial state/instruction')
        require(bool(row['plans']), 'Missing planning records')
        for i, plan in enumerate(row['plans']):
            require(plan['plan_index'] == i, 'Missing or reordered planning record')
            require(plan['prefill_token_counts'] == [98 if method == 'baseline' else 294],
                    'Wrong number/shape of prefill calls')
            require(plan['action_cache_token_counts'] == [98] * 10,
                    'Action NFE changed or future KV consumed')
            require(plan['action_mask_shapes'] == [[32, 130]] * 10, 'Wrong action mask shape')
            require(plan['current_cannot_see_future'] is True, 'Causal-mask violation')
            require(plan['emulate_precision_casts'] is False, 'Changed precision-cast behavior')
            action = np.asarray(plan['normalized_action'], dtype=np.float64)
            require(action.shape == (32, 7) and np.isfinite(action).all(), 'Invalid action tensor')
        indexed[method][k] = row
    require(all(set(rows) == EXPECTED for rows in indexed.values()), 'Missing matched episode')

    counts = Counter({name: 0 for name in ('both_success', 'baseline_only', 'joint_only', 'both_fail')})
    discordant, errors = [], []
    for k in sorted(EXPECTED):
        a, b = indexed['baseline'][k], indexed['joint'][k]
        outcome = ('both_success' if a['success'] and b['success'] else
                   'baseline_only' if a['success'] else 'joint_only' if b['success'] else 'both_fail')
        counts[outcome] += 1
        if outcome in ('baseline_only', 'joint_only'):
            discordant.append(dict(suite=k[0], task=k[1], episode=k[2], outcome=outcome))
        pa, pb = a['plans'][0], b['plans'][0]
        for field in FIRST_INPUT_KEYS:
            require(valid_digest(pa[field]) and pa[field] == pb[field], 'First-plan inputs differ: ' + field)
        delta = np.asarray(pb['normalized_action'], dtype=np.float64) - np.asarray(pa['normalized_action'], dtype=np.float64)
        error = float(np.sqrt(np.mean(delta ** 2)))
        require(math.isfinite(error), 'Non-finite action RMSE')
        errors.append(dict(suite=k[0], task=k[1], episode=k[2], rmse=error))

    def sr(keys):
        return {method: dict(successes=sum(indexed[method][k]['success'] for k in keys),
                             episodes=len(keys),
                             sr=sum(indexed[method][k]['success'] for k in keys) / len(keys))
                for method in METHODS}

    overall = sr(sorted(EXPECTED))
    gap = abs(overall['baseline']['successes'] - overall['joint']['successes'])
    passed = gap <= max_success_count_gap and len(discordant) <= max_disagreements
    values = [row['rmse'] for row in errors]
    return dict(settings=expected_settings, overall=overall, per_suite={s: sr(sorted(k for k in EXPECTED if k[0] == s)) for s in SUITES},
                per_task={f'{s}/task{t}': sr(sorted(k for k in EXPECTED if k[:2] == (s, t)))
                          for s in SUITES for t in range(3)},
                matched_outcomes=dict(counts), discordant_episodes=discordant,
                first_plan_action_rmse=dict(n=36, mean=float(np.mean(values)), median=float(np.median(values)),
                    p90=float(np.percentile(values, 90)), p95=float(np.percentile(values, 95)),
                    maximum=max(values), episodes=errors),
                criterion=dict(max_success_count_gap=max_success_count_gap, max_disagreements=max_disagreements),
                policy_sanity='PASS' if passed else 'FAIL', recommend_proceed='YES' if passed else 'NO')


def render(summary, timing):
    """Render verified aggregates; do not call on partial or synthetic collections."""
    ca, cc = timing['current_ms'], timing['joint_ms']
    require(math.isfinite(ca) and math.isfinite(cc) and ca > 0 and cc > 0, 'Invalid timing')
    lines = ['# Joint-path policy sanity and one-pass timing', '',
             f"Setting: H32 / N10 / E{summary['settings']['execution_horizon']}, shift 5, seed 42, BF16 compiled; "
             'production precision casts unchanged. Four suites, 12 tasks, 3 fixed initial states/task. '
             'Both methods rerun; Action-DiT uses only current KV.', '',
             '| Coverage | Baseline | Joint-current-only |', '|---|---:|---:|']
    groups = [('Overall', summary['overall']), *summary['per_suite'].items(), *summary['per_task'].items()]
    for label, methods in groups:
        cells = [f"{methods[m]['successes']}/{methods[m]['episodes']} ({100 * methods[m]['sr']:.2f}%)" for m in METHODS]
        lines.append(f'| {label} | {cells[0]} | {cells[1]} |')
    lines += ['', 'Matched outcomes: ' + ', '.join(f'{k}={v}' for k, v in summary['matched_outcomes'].items()) + '.', '']
    for row in summary['discordant_episodes']:
        lines.append(f"- {row['suite']}/task{row['task']}/episode{row['episode']}: {row['outcome']}")
    rmse = summary['first_plan_action_rmse']
    lines += ['', 'Normalized action RMSE on 36 matched first-planning states (verified identical inputs):',
              ', '.join(f'{k}={rmse[k]:.8f}' for k in ('mean', 'median', 'p90', 'p95', 'maximum')) + '.',
              'Later divergent rollout states are not treated as matched action inputs.', '',
              '| Path | Temporal slots | Mean latency |', '|---|---:|---:|',
              f'| Current-only C_A | 1 | {ca:.3f} ms |', f'| Joint C_C | 3 | {cc:.3f} ms |', '',
              f'C_C/C_A={cc/ca:.4f}; relative overhead={(cc-ca)/ca:.2%} (+{cc-ca:.3f} ms).',
              f"Timing artifact: `{timing['source']}`; SHA256 `{timing['source_sha256']}`.",
              timing['definition'], '',
              'Historical E12 extra-probe future-Video timing was 30.87 ms (eager helper with transfers). '
              'It is not a matched compiled three-slot comparator; no speedup claim or old-probe rerun. '
              'See `../timing_e10_e12_e16_20260922/RESULTS.md` in the local audit workspace.', '',
              'Practical criterion (not statistical equivalence): absolute success-count gap ≤ '
              f"{summary['criterion']['max_success_count_gap']}/36 and discordant pairs ≤ "
              f"{summary['criterion']['max_disagreements']}/36.", '', '```text',
              f"Policy sanity: {summary['policy_sanity']}", f'One-pass timing: Cc = {cc:.3f} ms',
              f"Recommended to proceed to KV_future1 vs KV_curr(t+16): {summary['recommend_proceed']}", '```', '']
    return '\n'.join(lines)
