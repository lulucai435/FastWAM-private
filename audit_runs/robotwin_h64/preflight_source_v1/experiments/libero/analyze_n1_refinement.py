"""Validate full episodes and summarize actual inference seconds, never NFE proxies."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from n1_refinement import METHODS, METHOD_SPECS, N1Policy
from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    if not len(a) or not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError('Missing/invalid steady-state timing samples')
    return dict(count=len(a), mean_s=float(a.mean()), median_s=float(np.median(a)),
                p25_s=float(np.percentile(a, 25)), p75_s=float(np.percentile(a, 75)))


def verify_episode(payload, baseline):
    key = (payload['suite'], payload['task'], payload['episode'])
    assert payload['complete'] and isinstance(payload['success'], bool)
    assert payload['initial_state'] == baseline['initial_state']
    assert payload['termination_reason'] == ('success' if payload['success'] else 'max_steps')
    policy = N1Policy(payload['method'])
    scheduler = WanContinuousFlowMatchScheduler()
    count = 0
    for index, p in enumerate(payload['plans']):
        spec = policy.begin_plan(0 if index == 0 else len(payload['plans'][index - 1]['executed_actions']))
        assert p['index'] == index and p['bootstrap'] == (index == 0)
        assert p['env_step'] == 30 + count
        assert 0 < p['action_seconds'] <= p['planning_seconds']
        assert p['compile_graphs_delta'] == 0
        assert np.isfinite([p['planning_seconds'], p['action_seconds']]).all()
        assert 1 <= len(p['executed_actions']) <= 10
        assert np.array_equal(p['executed_actions'], p['execution_action'][:len(p['executed_actions'])])
        dtype = {'torch.float32': torch.float32, 'torch.bfloat16': torch.bfloat16}[p['schedule_dtype']]
        if spec.prior is None:
            assert p['prior'] is None
        else:
            assert np.array_equal(p['prior'], spec.prior.numpy())
        sampling = {k: torch.tensor(p[k], dtype=torch.float32) for k in
                    ('initial_noise', 'initial_flow_state', 'timesteps', 'deltas')}
        sampling.update(requested_nfe=p['nfe'], actual_nfe=p['nfe'], start_sigma=p['start_sigma'])
        rebuilt = policy.accept(dict(action=torch.tensor(p['normalized_action']), sampling=sampling),
                                scheduler, schedule_dtype=dtype)
        assert rebuilt['prior_source'] == p['prior_source']
        assert rebuilt['ideal_sigma_nodes'] == p['ideal_sigma_nodes']
        if index == 0:
            error = np.sqrt(np.mean((np.asarray(p['normalized_action']) - baseline['bootstrap_normalized_action']) ** 2))
            assert error <= .001 and abs(error - p['historical_bootstrap_rmse']) < 1e-7
        count += len(p['executed_actions'])
    assert count == payload['control_steps']
    # Match the reviewed evaluator exactly, not upstream LIBERO defaults.
    limits = {'libero_spatial': 400, 'libero_object': 400, 'libero_goal': 400, 'libero_10': 700}
    assert count <= limits[key[0]]
    if not payload['success']:
        assert count == limits[key[0]]
    assert sum(p['nfe'] for p in payload['plans']) == 10 + (len(payload['plans']) - 1)


def analyze(output, inputs):
    baseline = json.loads(inputs.read_text())
    lookup = {(e['suite'], e['task'], e['episode']): e for e in baseline['episodes']}
    assert len(baseline['episodes']) == len(lookup) == 36
    assert set(lookup) == {(s, t, e) for s in ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
                           for t in range(3) for e in range(3)}
    marker = json.loads((output / 'COLLECTION_COMPLETE.json').read_text())
    assert len(marker['episodes']) == 144 and marker['methods'] == list(METHODS)
    runtime_raw = (output / 'runtime.json').read_bytes()
    assert hashlib.sha256(runtime_raw).hexdigest() == marker['runtime_sha256']
    runtime = json.loads(runtime_raw)
    assert runtime['inputs_sha256'] == hashlib.sha256(inputs.read_bytes()).hexdigest()
    assert runtime['methods'] == list(METHODS) and runtime['episodes_per_method'] == 36
    assert runtime['future_probes'] == runtime['future_rgb_decodes'] == runtime['per_state_n10_teachers'] == 0
    seen = set()
    methods = {method: [] for method in METHODS}
    for item in marker['episodes']:
        path = output / item['file']
        assert path.resolve().is_relative_to(output.resolve())
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == item['sha256']
        episode = json.loads(raw)
        assert episode['source_sha256'] == runtime['source_sha256']
        key = (episode['suite'], episode['task'], episode['episode'])
        identity = (episode['method'], *key)
        assert identity not in seen
        seen.add(identity)
        verify_episode(episode, lookup[key])
        assert episode['success'] == item['success']
        assert sum(p['nfe'] for p in episode['plans']) == item['action_nfe']
        methods[episode['method']].append(episode)
    assert seen == {(method, *key) for method in METHODS for key in lookup}
    assert runtime['baseline_environment_reruns'] == runtime['baseline_offline_replays'] == 0
    existing_raw = inputs.with_name('EXISTING_RESULTS.json').read_bytes()
    assert hashlib.sha256(existing_raw).hexdigest() == runtime['existing_results_sha256']
    existing = json.loads(existing_raw)
    result = dict(existing=existing, baseline=existing['baseline'], methods={})
    denominator = result['baseline']['total_measured_model_seconds']
    assert denominator > 0
    for method, episodes in methods.items():
        plans = [p for ep in episodes for p in ep['plans']]
        steady = [p for p in plans if not p['bootstrap']]
        summary = dict(successes=sum(e['success'] for e in episodes), episodes=36,
                       success_rate=sum(e['success'] for e in episodes) / 36,
                       planner_calls=len(plans), action_nfe=sum(p['nfe'] for p in plans),
                       total_measured_model_seconds=sum(p['planning_seconds'] for p in plans),
                       bootstrap_calls=sum(p['bootstrap'] for p in plans),
                       bootstrap_model_seconds=sum(p['planning_seconds'] for p in plans if p['bootstrap']),
                       steady_planning=stats([p['planning_seconds'] for p in steady]),
                       steady_action=stats([p['action_seconds'] for p in steady]),
                       total_inference_speedup=None, total_inference_time_reduction=None,
                       total_speedup_status='Existing measured N10 offline-replay denominator reused without rerun; new-job N1 totals, same hardware/software contract',
                       per_suite={}, per_task={})
        assert summary['bootstrap_calls'] == 36
        summary['total_inference_speedup'] = denominator / summary['total_measured_model_seconds']
        summary['total_inference_time_reduction'] = 1 - summary['total_measured_model_seconds'] / denominator
        summary['steady_latency_speedup_vs_83p87ms'] = .08387 / summary['steady_planning']['mean_s']
        summary['steady_latency_reduction_vs_83p87ms'] = 1 - summary['steady_planning']['mean_s'] / .08387
        for suite in sorted({e['suite'] for e in episodes}):
            subset = [e for e in episodes if e['suite'] == suite]
            summary['per_suite'][suite] = dict(successes=sum(e['success'] for e in subset), episodes=len(subset),
                                                success_rate=sum(e['success'] for e in subset) / len(subset))
            for task in range(3):
                selected = [e for e in subset if e['task'] == task]
                summary['per_task'][f'{suite}/task{task}'] = dict(successes=sum(e['success'] for e in selected), episodes=3,
                                                                 success_rate=sum(e['success'] for e in selected) / 3)
        result['methods'][method] = summary
    result['paired_prior_attribution'] = {}
    for suffix in ('s075', 's050'):
        zero = {(e['suite'], e['task'], e['episode']): e['success'] for e in methods['zero_prior_n1_' + suffix]}
        previous = {(e['suite'], e['task'], e['episode']): e['success'] for e in methods['previous_prior_n1_' + suffix]}
        result['paired_prior_attribution'][suffix] = dict(
            previous_only_success=sum(previous[k] and not zero[k] for k in zero),
            zero_only_success=sum(zero[k] and not previous[k] for k in zero),
            both_success=sum(zero[k] and previous[k] for k in zero),
            neither_success=sum(not zero[k] and not previous[k] for k in zero),
            previous_only_success_examples=[list(k) for k in zero if previous[k] and not zero[k]],
            zero_only_success_examples=[list(k) for k in zero if zero[k] and not previous[k]],
            unit='full matched closed-loop episode, not replanning transitions')
    return result


def render_report(result):
    """English results only after the full raw-record verifier succeeds."""
    old = result['existing']
    b = result['baseline']
    lines = ['# Matched closed-loop N1 audit', '',
             'Exactly four new methods, each 12 tasks × 3 initial states = 36 complete episodes.',
             'H32, E10, seed42, shift5 and released model/preprocessing settings are unchanged.',
             'All new episodes use one Full-N10 bootstrap, then only their assigned N1 policy.', '',
             '## Main comparison', '',
             '| Method | Sigma after bootstrap | NFE | Prior | Success / 36 | SR | Steady plan mean (ms) | Total planning (s) | Speedup vs N10 | Reduction |',
             '| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
             f'| Existing Full N10 | 1.00 | 10 | none | {b["successes"]}/36 | {b["successes"]/36:.2%} | {b["replay_planning"]["mean_s"]*1000:.3f} | {b["total_measured_model_seconds"]:.6f} | 1.000x | 0.00% |']
    rows = [('Existing Zero N2', .75, 2, 'zero', old['methods']['zero_prior_n2'])]
    for method, m in result['methods'].items():
        sigma, previous = METHOD_SPECS[method]
        rows.append(('Previous N1' if previous else 'Zero N1', sigma, 1, 'previous' if previous else 'zero', m))
    for name, sigma, nfe, prior, m in rows:
        lines.append(f'| {name} | {sigma:.2f} | {nfe} | {prior} | {m["successes"]}/36 | {m["success_rate"]:.2%} | {m["steady_planning"]["mean_s"]*1000:.3f} | {m["total_measured_model_seconds"]:.6f} | {m["total_inference_speedup"]:.3f}x | {m["total_inference_time_reduction"]:.2%} |')
    lines += ['', 'Existing Cold N2 (34/36) and Previous-prior N2 (33/36) are also retained in',
              '`SUMMARY.json`. No Full-N10 or N2 baseline rollout or offline replay was rerun.', '',
              'The N10 denominator reuses the previously measured 558-input offline replay total,',
              'not an NFE ratio or 558 times an average. It was measured in an earlier job.',
              'The runner requires the same GPU model, PyTorch and CUDA versions; cross-job',
              'load/clock variation remains a timing limitation. Historical standalone N10 mean',
              'was 83.87 ms; the table uses its existing full-replay mean. Total N1 time includes',
              'all 36 N10 bootstrap calls and excludes environment actions, loading, warm-up,',
              'compilation, validation and serialization. Steady-state latency excludes bootstrap.', '',
              '## Per-method inference accounting', '',
              '| Method | Planner calls | Action NFE | Bootstrap seconds | N1 Action mean (ms) | N1 plan median (ms) | N1 plan p25–p75 (ms) |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for method, m in result['methods'].items():
        s = m['steady_planning']
        lines.append(f'| {method} | {m["planner_calls"]} | {m["action_nfe"]} | {m["bootstrap_model_seconds"]:.6f} | {m["steady_action"]["mean_s"]*1000:.3f} | {s["median_s"]*1000:.3f} | {s["p25_s"]*1000:.3f}–{s["p75_s"]*1000:.3f} |')
    lines += ['', 'Action-range wall time includes the internal sampler-loop overhead. Complete-plan',
              'time includes preprocessing, prior construction, inference and action conversion.',
              'Both use CUDA synchronization, including the same extra Action-range synchronization',
              'boundaries as the existing timing baseline. Totals reflect trajectory lengths as well',
              'as per-call speed. No measured planning call is allowed to compile a new graph.', '',
              '## Matched prior attribution', '',
              '| Sigma | Both succeed | Zero only | Previous only | Both fail | Previous minus zero SR |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for suffix, pair in result['paired_prior_attribution'].items():
        sigma = .75 if suffix == 's075' else .5
        delta = (pair['previous_only_success'] - pair['zero_only_success']) / 36
        lines.append(f'| {sigma:.2f} | {pair["both_success"]} | {pair["zero_only_success"]} | {pair["previous_only_success"]} | {pair["neither_success"]} | {delta*100:+.2f} percentage points |')
    for suffix, pair in result['paired_prior_attribution'].items():
        lines += ['', f'### {suffix}: discordant episodes (zero-based task/initial-state IDs)', '',
                  'Previous-only successes: `' + json.dumps(pair['previous_only_success_examples']) + '`.',
                  'Zero-only successes: `' + json.dumps(pair['zero_only_success_examples']) + '`.']
    lines += ['', 'These are paired descriptive results from 36 full episodes, not independent',
              'replanning-transition samples or proof of statistical equivalence. Compare prior',
              'benefit within each sigma; reducing sigma also changes the noise level, not only',
              'the prior weight. Per-suite and per-task SR are available in `SUMMARY.json`.', '',
              '## Verified policy invariants', '',
              '- Each post-bootstrap sampler has exactly one Action forward and delta=-sigma:',
              '  proper 0.75→0 or 0.50→0, never a prefix of an N10 schedule.',
              '- Previous prior is exactly `[own_previous_A[10:32], zeros(10,7)]` in normalized space.',
              '- Initial states are exactly 0.75*epsilon, 0.25*p+0.75*epsilon, 0.5*epsilon,',
              '  or 0.5*p+0.5*epsilon as assigned. Seed42 CPU-local noise is unchanged.',
              '- All generated/executed prefixes, cadence, initial states, bootstrap outputs,',
              '  full-episode termination, artifact hashes and zero in-timer compilation are checked.',
              '- No post-bootstrap N10 teacher, R_t, future Video-DiT probe, predicted-future RGB',
              '  decode, adaptive N/sigma, conditional prior gating, training or extra sweep.', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.output, args.inputs)
    with (args.output / 'SUMMARY.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    with (args.output / 'RESULTS.md').open('x') as stream:
        stream.write(render_report(result))
