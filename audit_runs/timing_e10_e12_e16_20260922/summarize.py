"""Summarize standalone timings without relabeling them as historical timings."""
import argparse
import json
import math
from pathlib import Path
import statistics


SUITES = {'libero_spatial', 'libero_object', 'libero_goal', 'libero_10'}


def distribution(values):
    values = sorted(float(v) for v in values)
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError('Expected finite positive measured durations')

    def percentile(fraction):
        index = (len(values) - 1) * fraction
        left = int(index)
        right = min(left + 1, len(values) - 1)
        return values[left] + (values[right] - values[left]) * (index - left)

    return dict(n=len(values), mean_s=statistics.mean(values), median_s=statistics.median(values),
                p25_s=percentile(.25), p75_s=percentile(.75))


def summarize(result, recovered):
    if result.get('completed') is not True:
        raise ValueError('Incomplete benchmark')
    policy = dict(H=32, N=10, start_sigma=1, sigma_shift=5, compile=True)
    if result.get('normal_policy') != policy:
        raise ValueError('Different normal policy')
    states = result['states']
    if len(states) != 4 or {s['suite'] for s in states} != SUITES:
        raise ValueError('Expected exactly one frozen state per suite')
    output = dict(kind='standalone_benchmark_summary_not_historical_time_recovery',
                  hardware={k: result[k] for k in ('gpu', 'gpu_memory_bytes', 'torch', 'cuda')},
                  per_suite={}, historical_comparison={}, limitations=[
                      'Four frozen states, not a latency census of all historical planning inputs.',
                      'Planning time includes preprocessing/action conversion; not GPU-kernel-only time.',
                      'Component passes have extra synchronization; use uninstrumented total for ratios.',
                      'Environment samples are short OSMesa fragments, not complete episodes.',
                      'Headroom is a necessary timing condition, not a measured asynchronous speedup.',
                      'Probe helpers are eager and include CPU transfers; not an optimized deployment.',
                      'Historical normal model, env-step and rollout times remain unobserved.'])
    pooled = {}
    for row in states:
        if len(row['normal_plan_seconds']) < 5 or len(row['probes']) < 5:
            raise ValueError('Too few steady-state samples')
        if not row['warmup_seconds'] or len(row['component_passes']) != 5:
            raise ValueError('Missing warmup/component evidence')
        env = [e for e in row['environment'] if not e['warmup']]
        if len(env) != 5 or any(any(e['done']) for e in env):
            raise ValueError('Environment fragments incomplete or terminal; review before summarizing')
        samples = dict(plan=row['normal_plan_seconds'],
                       export_plan=row['export_plan_seconds'],
                       two_actions=[e['two_actions_s'] for e in env],
                       six_actions=[e['six_actions_s'] for e in env])
        for name in ('rgb_total_s', 'feature_total_s', 'future_video_s', 'decode_s',
                     'realized_preprocess_s', 'rgb_residual_s', 'feature_residual_with_encodes_s'):
            samples[name.removesuffix('_s')] = [p[name] for p in row['probes']]
        for name in ('total_s', 'vae_encode', 'text_encoder', 'video_prepare',
                     'video_prefill', 'action_forward', 'misc_s'):
            samples['instrumented_' + name.removesuffix('_s')] = [p[name] for p in row['component_passes']]
        for name, values in samples.items():
            pooled.setdefault(name, []).extend(values)
        summary = {name: distribution(values) for name, values in samples.items()}
        summary['ratios'] = ratios(summary)
        summary['warmup_excluded_seconds'] = row['warmup_seconds']
        output['per_suite'][row['suite']] = summary
    output['pooled'] = {name: distribution(values) for name, values in pooled.items()}
    output['pooled']['ratios'] = ratios(output['pooled'])
    for setting, historical in recovered['settings'].items():
        suite_calls = {suite: sum(e['planner_calls'] for e in historical['episode_inventory']
                                 if e['key'][0] == suite) for suite in SUITES}
        estimated = sum(suite_calls[suite] * output['per_suite'][suite]['plan']['mean_s'] for suite in SUITES)
        output['historical_comparison'][setting] = dict(
            successes=historical['successes'], episodes=historical['episodes'],
            planner_calls=historical['planner_calls'], planner_calls_per_episode=historical['planner_calls_per_episode'],
            normal_action_nfe=historical['normal_action_nfe'],
            historical_normal_model_seconds=None, historical_environment_seconds=None,
            historical_normal_rollout_seconds=None,
            benchmark_estimated_planning_seconds=estimated,
            estimation='Historical per-suite call counts times one frozen-state mean per suite; includes preprocessing. NOT measured historical model time.')
    base = output['historical_comparison']['10']
    for setting in ('12', '16'):
        row = output['historical_comparison'][setting]
        row['vs_e10'] = dict(
            measured_call_reduction=1 - row['planner_calls'] / base['planner_calls'],
            measured_nfe_reduction=1 - row['normal_action_nfe'] / base['normal_action_nfe'],
            estimated_planning_seconds_saved=base['benchmark_estimated_planning_seconds'] - row['benchmark_estimated_planning_seconds'],
            estimated_planning_time_reduction=1 - row['benchmark_estimated_planning_seconds'] / base['benchmark_estimated_planning_seconds'],
            measured_historical_model_time_reduction=None, measured_historical_rollout_time_reduction=None)
    return output


def ratios(summary):
    result = {}
    for statistic in ('mean_s', 'median_s'):
        plan = summary['plan'][statistic]
        result[statistic.removesuffix('_s')] = dict(
            plan_over_two_actions=plan / summary['two_actions'][statistic],
            plan_over_six_actions=plan / summary['six_actions'][statistic],
            rgb_probe_over_plan=summary['rgb_total'][statistic] / plan,
            feature_probe_over_plan=summary['feature_total'][statistic] / plan,
            cache_export_plan_minus_normal_s=summary['export_plan'][statistic] - plan)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--recovered', type=Path, default=Path(__file__).with_name('RECOVERED.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = summarize(json.loads(args.result.read_text()), json.loads(args.recovered.read_text()))
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
