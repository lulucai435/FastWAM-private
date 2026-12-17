"""Validate and summarize a complete offline KV audit; no threshold fitting."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from video_kv_reuse_audit import (EPSILON, SAMPLERS, SIGNALS, action_errors, build_catalog,
                                  correlations, distribution, sha256)
from video_kv_reuse_runtime import tensor_signature
from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

MODES = ('fresh', 'reuse', 'same', 'wrong')
SAME_KV_TOLERANCE = 1e-6


def verify_kv_statistics(kv, layers):
    stats = kv['sufficient_statistics']
    assert len(stats) == len(kv['layers']) == layers and layers > 0
    sums, count = np.zeros(4), 0
    for row, measured in zip(stats, kv['layers']):
        n = row['elements']
        values = np.array([row[k] for k in ('delta_squared', 'current_squared', 'previous_squared', 'dot')])
        assert isinstance(n, int) and n > 0 and np.isfinite(values).all() and (values[:3] >= 0).all()
        # Float32 reductions introduce rounding; the separately reduced squared
        # difference is authoritative when two large nearly equal norms cancel.
        assert np.isclose(values[0], values[1] + values[2] - 2 * values[3],
                          rtol=1e-4, atol=1e-5 * max(values[1], values[2], 1))
        assert abs(values[3]) <= np.sqrt(values[1] * values[2]) * (1 + 1e-5) + EPSILON
        _verify_norm_metrics(values, n, measured)
        sums += values
        count += n
    _verify_norm_metrics(sums, count, kv['aggregate'])


def _verify_norm_metrics(v, count, actual):
    delta, na, nb = np.sqrt(v[:3])
    cosine = 0. if na == nb == 0 else 1 - np.clip(v[3] / max(na * nb, EPSILON), -1, 1)
    expected = dict(l2=delta / np.sqrt(count), relative=delta / (nb + EPSILON), cosine=cosine)
    assert actual['elements'] == count
    for signal, value in expected.items():
        assert np.isclose(actual[signal], value, rtol=1e-10, atol=1e-12), signal


def verify_row(row, transition, state, *, layers, dtype, proprio, prompt):
    for key in ('previous', 'current', 'wrong_donor', 'baseline_success'):
        assert row[key] == transition[key], key
    assert row['observation_sha256'] == state['observation_sha256']
    assert set(row['samplers']) == set(SAMPLERS)
    latent = row['latent_drift']
    assert set(latent) == set(SIGNALS) and np.isfinite(list(latent.values())).all()
    assert latent['l2'] >= 0 and latent['relative'] >= 0 and 0 <= latent['cosine'] <= 2
    verify_kv_statistics(row['kv_drift'], layers)
    noise = torch.randn((1, 32, 7), generator=torch.Generator(device='cpu').manual_seed(42))[0]
    scheduler = WanContinuousFlowMatchScheduler()
    expected_proprio = tensor_signature(torch.as_tensor(proprio))
    fresh_latents = []
    for sampler, (nfe, sigma) in SAMPLERS.items():
        calls = row['samplers'][sampler]['calls']
        assert set(calls) == set(MODES)
        order = row['samplers'][sampler]['order']
        assert order in (['fresh', 'reuse', 'same', 'wrong'], ['reuse', 'fresh', 'same', 'wrong'])
        fresh = calls['fresh']
        fresh_latents.append(fresh['current_latent'])
        expected_t, expected_d = scheduler.build_inference_schedule(nfe, torch.device('cpu'), dtype,
                                                                  shift_override=5, start_sigma=sigma)
        for mode, call in calls.items():
            assert call['current_key'] == row['current']
            expected_key = row['previous'] if mode == 'reuse' else row['wrong_donor'] if mode == 'wrong' else row['current']
            assert call['kv_source_key'] == expected_key
            assert call['prompt'] == prompt
            assert set(call['conditioning']) == {'latents_action', 'timestep_action', 'context',
                                                 'context_mask', 'action_attention_mask', 'proprio', 'input_image'}
            assert call['conditioning'] == fresh['conditioning']
            assert call['conditioning']['proprio'] == expected_proprio
            assert call['current_latent'] == fresh['current_latent']
            assert call['compile_graphs_delta'] == 0 and call['rng_unchanged'] is True
            assert call['counts'] == dict(vae=1, text=1, prefill_entry=1,
                                          prefill_compute=int(mode == 'fresh'), action=nfe, inference=1)
            sampling = call['sampling']
            assert (sampling['requested_nfe'], sampling['actual_nfe'], sampling['start_sigma']) == (nfe, nfe, sigma)
            assert np.array_equal(sampling['initial_noise'], noise.numpy())
            assert np.array_equal(sampling['initial_flow_state'], (sigma * noise).numpy())
            assert np.array_equal(sampling['timesteps'], expected_t.float().numpy())
            assert np.array_equal(sampling['deltas'], expected_d.float().numpy())
            initial_sig = tensor_signature((sigma * noise).unsqueeze(0).to(dtype))
            assert call['conditioning']['latents_action'] == initial_sig
            assert call['conditioning']['timestep_action'] == tensor_signature(expected_t[:1])
            assert np.asarray(call['action']).shape == (32, 7) and np.isfinite(call['action']).all()
            times = call['timing']
            assert set(times) == {'vae', 'prefill_or_lookup', 'action', 'planning'} | ({'drift'} if mode == 'reuse' else set())
            assert all(np.isfinite(t) and 0 < t <= times['planning'] for t in times.values())
            if mode == 'reuse':
                np.testing.assert_allclose(call['latent_drift'], [latent[s] for s in SIGNALS], rtol=1e-6, atol=1e-7)
            else:
                assert call['latent_drift'] is None
        same_difference = np.abs(np.asarray(calls['same']['action']) - fresh['action'])
        assert same_difference.max() <= SAME_KV_TOLERANCE, 'Same-KV replay failed'
        if sampler == 'full_n10':
            errors = action_errors(fresh['action'], state['expected']['normalized_action'])
            assert errors['h32'] <= .001, 'Fresh N10 no longer reproduces recorded baseline'
    assert fresh_latents[0] == fresh_latents[1]


def summarize(rows):
    """Pure statistics after validation; also usable for synthetic unit tests."""
    if not rows:
        raise ValueError('No transitions')
    tasks = [f"{r['current'][0]}/task{r['current'][1]}" for r in rows]
    z = {s: [r['latent_drift'][s] for r in rows] for s in SIGNALS}
    layers = len(rows[0]['kv_drift']['layers'])
    result = dict(transitions=len(rows), episodes=len({tuple(r['current'][:3]) for r in rows}),
                  tasks=len(set(tasks)), failed_episode_transitions=sum(not r['baseline_success'] for r in rows),
                  latent_distributions={s: distribution(v) for s, v in z.items()}, samplers={},
                  kv_diagnostics={}, same_kv_tolerance=SAME_KV_TOLERANCE,
                  correlation_convention='Demean raw variables within suite/task, then Spearman; equal transition weighting',
                  threshold_note='Descriptive strict error fractions only; no deployment gate or threshold selected')
    kv_targets = [('aggregate', [r['kv_drift']['aggregate'] for r in rows])]
    kv_targets += [(f'layer_{i:02d}', [r['kv_drift']['layers'][i] for r in rows]) for i in range(layers)]
    for name, values in kv_targets:
        result['kv_diagnostics'][name] = dict(
            distributions={s: distribution([v[s] for v in values]) for s in SIGNALS},
            latent_to_kv={zs: {ks: correlations(z[zs], [v[ks] for v in values], tasks)
                              for ks in SIGNALS} for zs in SIGNALS})
    for sampler in SAMPLERS:
        errors = {mode: [action_errors(r['samplers'][sampler]['calls'][mode]['action'],
                                      r['samplers'][sampler]['calls']['fresh']['action']) for r in rows]
                  for mode in ('reuse', 'same', 'wrong')}
        y = np.array([e['k10'] for e in errors['reuse']])
        wrong = np.array([e['k10'] for e in errors['wrong']])
        fresh_times = np.array([r['samplers'][sampler]['calls']['fresh']['timing']['planning'] for r in rows])
        reuse_times = np.array([r['samplers'][sampler]['calls']['reuse']['timing']['planning'] for r in rows])
        summary = dict(errors={mode: {prefix: distribution([e[prefix] for e in values])
                                      for prefix in ('k4', 'k10', 'h32')} for mode, values in errors.items()},
            fractions_below={str(t): float(np.mean(y < t)) for t in (.01, .02, .05)},
            latent_to_action={s: correlations(z[s], y, tasks) for s in SIGNALS},
            kv_to_action={name: {s: correlations([v[s] for v in values], y, tasks) for s in SIGNALS}
                          for name, values in kv_targets},
            wrong_control=dict(paired_k10_increase=distribution(wrong-y),
                               fraction_larger_than_previous=float(np.mean(wrong > y)),
                               mean_error_ratio=None if y.mean() == 0 else float(wrong.mean()/y.mean()),
                               interpretation='Report observed effect; a small/negative contrast does not establish a successful negative control'),
            timing=dict(fresh_planning_seconds=distribution(fresh_times),
                        reused_planning_seconds=distribution(reuse_times),
                        fresh_prefill_seconds=distribution([r['samplers'][sampler]['calls']['fresh']['timing']['prefill_or_lookup'] for r in rows]),
                        drift_seconds=distribution([r['samplers'][sampler]['calls']['reuse']['timing']['drift'] for r in rows]),
                        paired_reduction_percent=distribution(100*(1-reuse_times/fresh_times)),
                        reduction_of_mean_percent=float(100*(1-reuse_times.mean()/fresh_times.mean())),
                        measured_fresh_total_seconds=float(fresh_times.sum()),
                        measured_reuse_total_seconds=float(reuse_times.sum())), per_task={})
        for mode in ('fresh', 'reuse'):
            for stage in ('vae', 'action'):
                summary['timing'][f'{mode}_{stage}_seconds'] = distribution([
                    r['samplers'][sampler]['calls'][mode]['timing'][stage] for r in rows])
        for task in sorted(set(tasks)):
            indices = [i for i, t in enumerate(tasks) if t == task]
            summary['per_task'][task] = dict(
                transitions=len(indices),
                errors={mode: {prefix: distribution([errors[mode][i][prefix] for i in indices])
                               for prefix in ('k4', 'k10', 'h32')} for mode in errors},
                fractions_below={str(t): float(np.mean(y[indices] < t)) for t in (.01, .02, .05)},
                wrong_fraction_larger=float(np.mean(wrong[indices] > y[indices])))
        result['samplers'][sampler] = summary
    return result


def analyze(output, shared):
    output, shared = Path(output), Path(shared)
    catalog = build_catalog(shared)
    states = {tuple(s['key']): s for s in catalog['states']}
    marker = json.loads((output / 'COLLECTION_COMPLETE.json').read_text())
    assert len(marker['transitions']) == 522
    assert marker['runtime_sha256'] == sha256(output / 'runtime.json')
    runtime = json.loads((output / 'runtime.json').read_text())
    # Local import avoids the runner's top-level verify_row import cycle.
    from run_video_kv_reuse_audit import verify_manifest
    assert Path(runtime['shared_directory']).resolve() == shared.resolve()
    assert verify_manifest(Path(runtime['harness_directory'])) == runtime['harness_sha256']
    assert sha256(Path(runtime['harness_directory'])/'run_video_kv_reuse_audit.py') == runtime['runner_sha256']
    assert verify_manifest(shared) == runtime['shared_harness_sha256'] == 'a04f83947a895cf79e093a5624816e27d8e3151e141c40bcd26be4bff51ffe20'
    assert verify_manifest(Path(runtime['source_directory']), 'SOURCE_MANIFEST.json', 'content_sha256') == runtime['source_sha256'] == 'c73d737887edf870752086a491479cb6c477a85afc0a2710eacdeeab79ed12bb'
    assert sha256(output/'config.yaml') == runtime['config_sha256']
    assert runtime['replay_inputs_sha256'] == catalog['replay_inputs_sha256']
    assert runtime['baseline_inputs_sha256'] == catalog['inputs_sha256']
    assert runtime['samplers'] == list(SAMPLERS)
    for flag in ('environment_episodes', 'environment_steps', 'future_probes', 'future_rgb_decodes',
                 'previous_action_priors', 'adaptive_choices', 'text_embedding_cache'):
        assert runtime[flag] == 0, flag
    assert runtime['interpretation'] == 'genuine_old_kv_current_explicit_proprio'
    assert runtime['evaluated_planner_calls'] == 4176 and runtime['evaluated_action_nfe'] == 22968
    setup = runtime['cache_setup']
    assert len(setup) == runtime['cache_setup_planner_calls'] == runtime['cache_setup_action_nfe'] == 36
    assert {tuple(r['key']) for r in setup} == {(*tuple(t['current'][:3]), 0) for t in catalog['transitions']}
    assert all(r['counts'] == dict(vae=1, text=1, prefill_entry=1, prefill_compute=1, action=1, inference=1)
               and r['compile_graphs_delta'] == 0 for r in setup)
    assert len(runtime['warmup']) == runtime['warmup_planner_calls'] == 26
    assert sum(r['counts']['action'] for r in runtime['warmup']) == runtime['warmup_action_nfe'] == 134
    dtype = {'torch.bfloat16': torch.bfloat16, 'torch.float32': torch.float32}[runtime['model_dtype']]
    expected = {tuple(t['current']): t for t in catalog['transitions']}
    seen, rows = set(), []
    for item in marker['transitions']:
        path = output / item['file']
        assert path.resolve().is_relative_to(output.resolve()) and sha256(path) == item['sha256']
        row = json.loads(path.read_text())
        key = tuple(row['current'])
        assert key in expected and key not in seen and item['current'] == list(key)
        seen.add(key)
        state = states[key]
        with np.load(shared / state['observation_file'], allow_pickle=False) as data:
            proprio = data['normalized_proprio'].copy()
        prompt = runtime['prompt_template'].format(task=state['instruction'])
        verify_row(row, expected[key], state, layers=runtime['layer_count'], dtype=dtype,
                   proprio=proprio, prompt=prompt)
        rows.append(row)
    assert seen == set(expected)
    rows.sort(key=lambda r: tuple(r['current']))
    result = summarize(rows)
    assert (result['transitions'], result['episodes'], result['tasks'], result['failed_episode_transitions']) == (522, 36, 12, 69)
    result['runtime'] = runtime
    return result


def render_report(result):
    def number(value):
        return 'undefined' if value is None else f'{value:.6f}'
    methods = list(SAMPLERS)
    lines = ['# Offline Video-KV reuse audit', '',
             f"{result['transitions']} E10 transitions from {result['episodes']} historical episodes and {result['tasks']} tasks.",
             f"Failed-episode transitions retained: {result['failed_episode_transitions']}. No new environment rollout.", '',
             'Only Video K/V tensors are substituted; explicit proprio, text, observation, initial noise,',
             'schedule and Action-DiT inputs other than K/V remain current and paired. Genuine old KV',
             'can itself encode old proprio; this is not a pure image-only intervention.', '',
             '## Normalized action errors', '',
             '| Metric | Full N10 | Zero N1, sigma 0.5 |', '| --- | ---: | ---: |']
    for prefix in ('k4', 'k10', 'h32'):
        for stat in ('mean', 'median'):
            values = [number(result['samplers'][m]['errors']['reuse'][prefix][stat]) for m in methods]
            lines.append(f'| {stat} {prefix.upper()} RMSE | ' + ' | '.join(values) + ' |')
    lines += ['', '## Descriptive error fractions', '',
              '| Strict K10 error bound | Full N10 | Zero N1, sigma 0.5 |', '| --- | ---: | ---: |']
    for bound in ('.01', '.02', '.05'):
        values = [f"{100*result['samplers'][m]['fractions_below'][str(float(bound))]:.2f}%" for m in methods]
        lines.append(f'| < {bound} | ' + ' | '.join(values) + ' |')
    for method in methods:
        s = result['samplers'][method]
        lines += ['', f'## {method}: cheap latent drift versus K10 action error', '',
                  '| Signal | Pooled Spearman rho | Task-demeaned rho |', '| --- | ---: | ---: |']
        for signal in SIGNALS:
            c = s['latent_to_action'][signal]
            lines.append(f"| {signal} | {number(c['pooled']['rho'])} | {number(c['task_demeaned']['rho'])} |")
        lines += ['', '### Per-task distributions and correlations', '',
                  '| Task | Transitions | Mean K10 | Median K10 | p90 K10 | L2 rho | Relative rho | Cosine rho |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for task, task_summary in s['per_task'].items():
            e = task_summary['errors']['reuse']['k10']
            values = [number(s['latent_to_action'][signal]['per_task'][task]['rho']) for signal in SIGNALS]
            lines.append(f"| {task} | {task_summary['transitions']} | {e['mean']:.6f} | {e['median']:.6f} | {e['p90']:.6f} | " + ' | '.join(values) + ' |')
        lines += ['', '### Oracle KV drift (not a deployable gate)', '',
                  '| Layer | Mean relative KV drift | Relative KV/error rho | Task-demeaned rho |',
                  '| --- | ---: | ---: | ---: |']
        for name, corr in s['kv_to_action'].items():
            mean = result['kv_diagnostics'][name]['distributions']['relative']['mean']
            lines.append(f"| {name} | {mean:.6f} | {number(corr['relative']['pooled']['rho'])} | {number(corr['relative']['task_demeaned']['rho'])} |")
        lines += ['', '### Controls', '',
                  f"Same-KV H32 RMSE: mean {s['errors']['same']['h32']['mean']:.8g}, maximum {s['errors']['same']['h32']['max']:.8g}.",
                  f"Wrong-KV K10 RMSE: mean {s['errors']['wrong']['k10']['mean']:.6f}, median {s['errors']['wrong']['k10']['median']:.6f}.",
                  f"Wrong minus previous K10 error: mean {s['wrong_control']['paired_k10_increase']['mean']:.6f}; wrong larger on {100*s['wrong_control']['fraction_larger_than_previous']:.2f}% of transitions.",
                  f"Ratio of wrong to previous mean error: {number(s['wrong_control']['mean_error_ratio'])}.",
                  'The donor task is fixed in advance. Do not assume the negative control worked if its observed contrast is small.',
                  '', '### Synchronized steady-state timing', '',
                  '| Stage/path | Mean ms | Median ms |', '| --- | ---: | ---: |']
        for key in ('fresh_vae_seconds', 'reuse_vae_seconds', 'fresh_prefill_seconds', 'drift_seconds',
                    'fresh_action_seconds', 'reuse_action_seconds', 'fresh_planning_seconds', 'reused_planning_seconds'):
            t = s['timing'][key]
            lines.append(f"| {key} | {1000*t['mean']:.3f} | {1000*t['median']:.3f} |")
        lines += ['', f"Reduction of mean planning latency: {s['timing']['reduction_of_mean_percent']:.2f}%.",
                  f"Mean paired per-plan reduction: {s['timing']['paired_reduction_percent']['mean']:.2f}%."]
    lines += ['', '## Cheap latent drift versus actual KV staleness', '',
              '| Latent signal | Aggregate relative KV rho | Task-demeaned rho |', '| --- | ---: | ---: |']
    for signal in SIGNALS:
        c = result['kv_diagnostics']['aggregate']['latent_to_kv'][signal]['relative']
        lines.append(f"| {signal} | {number(c['pooled']['rho'])} | {number(c['task_demeaned']['rho'])} |")
    lines += ['', '## Interpretation limits', '',
              'The errors quantify one-interval conditioning staleness on recorded N10 trajectories,',
              'not closed-loop success of a KV-reuse controller. Small normalized-action error is not a',
              'guarantee of task success. The Zero N1 diagnostic uses these same states, not its own rollouts.',
              'Task-demeaned correlations subtract raw within-task means before ranking. All transitions',
              'are equally weighted; they are dependent within episodes. No IID p-values are asserted.',
              'Correlations describe association, not a validated safe gate. Even strong correlation',
              'does not establish reliable tail-error control. No predictor or threshold was selected.',
              'Text encoding is repeated in both paths. Reuse timing includes current VAE encode and',
              'cheap latent drift, but no current Video prefill. Oracle KV diagnostics and archival',
              'copies are excluded from planning timing. Synchronization adds instrumentation overhead.',
              'The full JSON contains all K4/K10/H32 distributions, per-task controls and all latent/KV',
              'signal combinations for every layer, including undefined-correlation explanations.', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shared', type=Path, required=True)
    args = parser.parse_args()
    summary = analyze(args.output, args.shared)
    (args.output / 'SUMMARY.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    (args.output / 'RESULTS.md').write_text(render_report(summary))
    print(json.dumps(dict(verified_transitions=summary['transitions'], samplers=list(summary['samplers']))))
