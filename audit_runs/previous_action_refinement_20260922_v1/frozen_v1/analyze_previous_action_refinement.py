"""Validate full episodes and summarize actual inference seconds, never NFE proxies."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from previous_action_refinement import METHODS, PreviousActionPolicy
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
    policy = PreviousActionPolicy(payload['method'])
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
    assert sum(p['nfe'] for p in payload['plans']) == 10 + 2 * (len(payload['plans']) - 1)


def verify_baseline_replay(output, inputs, runtime, baseline):
    raw = (output / 'BASELINE_REPLAY.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == runtime['baseline_replay_sha256']
    replay = json.loads(raw)
    manifest_raw = inputs.with_name('BASELINE_REPLAY_INPUTS.json').read_bytes()
    assert hashlib.sha256(manifest_raw).hexdigest() == replay['inputs_sha256']
    manifest = json.loads(manifest_raw)
    assert manifest['baseline_inputs_sha256'] == runtime['inputs_sha256']
    assert replay['kind'] == 'offline_inference_replay_of_recorded_baseline_inputs'
    assert replay['environment_steps'] == manifest['environment_steps'] == 0
    expected = {tuple(e['key']): e for e in manifest['states']}
    keys = {(e['suite'], e['task'], e['episode'], i)
            for e in baseline['episodes'] for i in range(e['baseline_plans'])}
    assert len(expected) == len(manifest['states']) == len(replay['states']) == len(keys) == 558
    assert set(expected) == keys
    seen = set()
    scheduler = WanContinuousFlowMatchScheduler()
    for item in replay['states']:
        key = tuple(item['key'])
        assert key not in seen and key in expected
        seen.add(key)
        reference, p = expected[key], item['plan']
        assert item['observation_sha256'] == reference['observation_sha256']
        assert p['env_step'] == reference['env_step']
        assert p['bootstrap'] and p['index'] == 0 and p['prior'] is None
        assert p['nfe'] == 10 and p['start_sigma'] == 1 and p['executed_actions'] == []
        assert p['compile_graphs_delta'] == 0
        assert np.isfinite([p['action_seconds'], p['planning_seconds']]).all()
        assert 0 < p['action_seconds'] <= p['planning_seconds']
        for name in ('initial_noise', 'initial_flow_state', 'timesteps', 'deltas'):
            assert np.array_equal(p[name], reference['expected'][name])
        policy = PreviousActionPolicy('cold_n2')
        policy.begin_plan(0)
        sampling = {k: torch.tensor(p[k], dtype=torch.float32) for k in
                    ('initial_noise', 'initial_flow_state', 'timesteps', 'deltas')}
        sampling.update(requested_nfe=10, actual_nfe=10, start_sigma=1.)
        dtype = {'torch.float32': torch.float32, 'torch.bfloat16': torch.bfloat16}[p['schedule_dtype']]
        policy.accept(dict(action=torch.tensor(p['normalized_action']), sampling=sampling),
                      scheduler, schedule_dtype=dtype)
        error = float(np.sqrt(np.mean((np.asarray(p['normalized_action']) -
                                      reference['expected']['normalized_action']) ** 2)))
        assert error <= .001 and abs(error - p['historical_bootstrap_rmse']) < 1e-7
    total = sum(r['plan']['planning_seconds'] for r in replay['states'])
    assert np.isclose(total, replay['total_measured_model_seconds'], rtol=1e-12, atol=0)
    assert replay['action_nfe'] == manifest['expected_action_nfe'] == 5580
    return dict(total_measured_model_seconds=total, measurement_kind=replay['kind'],
                action_nfe=5580, environment_steps_rerun=0,
                replay_planning=stats([r['plan']['planning_seconds'] for r in replay['states']]),
                replay_action=stats([r['plan']['action_seconds'] for r in replay['states']]))


def analyze(output, inputs):
    baseline = json.loads(inputs.read_text())
    lookup = {(e['suite'], e['task'], e['episode']): e for e in baseline['episodes']}
    marker = json.loads((output / 'COLLECTION_COMPLETE.json').read_text())
    assert len(marker['episodes']) == 108 and marker['methods'] == list(METHODS)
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
    result = dict(baseline=dict(successes=35, episodes=36, planner_calls=558,
                               plan_ms=83.87, historical_measured_model_seconds=None), methods={})
    result['baseline'].update(verify_baseline_replay(output, inputs, runtime, baseline))
    denominator = result['baseline']['total_measured_model_seconds']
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
                       total_speedup_status='Measured new-policy totals / measured offline replay of 558 historical inputs; not historical timestamps',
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
    zero = {(e['suite'], e['task'], e['episode']): e['success'] for e in methods['zero_prior_n2']}
    previous = {(e['suite'], e['task'], e['episode']): e['success'] for e in methods['previous_prior_n2']}
    result['paired_prior_attribution'] = dict(
        previous_only_success=sum(previous[k] and not zero[k] for k in zero),
        zero_only_success=sum(zero[k] and not previous[k] for k in zero),
        both_success=sum(zero[k] and previous[k] for k in zero),
        neither_success=sum(not zero[k] and not previous[k] for k in zero),
        unit='full matched closed-loop episode, not replanning transitions')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.output, args.inputs)
    with (args.output / 'SUMMARY.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
