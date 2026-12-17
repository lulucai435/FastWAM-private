"""Validate immutable measured artifacts, aggregate by allocation, and render the audit.

CPU-only analysis; never submits jobs or changes measurements. Requires numpy/matplotlib.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ATTEMPTS = ('a4_01e02', 'a5_01e02_recovery')
FULL = ['eager_full', 'compile_full', 'graph_full', 'compile_graph_full']
SKIPS = lambda mode: [f'{mode}_{v}_{f}' for f in (25, 50, 75) for v in ('bypass', 'cached')]
EXPECTED = {ATTEMPTS[0]: FULL + SKIPS('eager'),
            ATTEMPTS[1]: ['eager_full', 'compile_graph_full'] + SKIPS('compile_graph')}


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    with (ROOT/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dump(name, value):
    (ROOT/name).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(rows, key):
    x = np.array([float(r[key]) for r in rows])
    assert np.isfinite(x).all() and (x > 0).all()
    return float(x.mean()), float(np.median(x)), float(np.percentile(x, 90))


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    manifests = ['experiment_manifest.json', 'recovery_manifest.json', 'source_manifest.json']
    for name in manifests:
        for rel, expected in json.loads((ROOT/name).read_text())['files'].items():
            assert digest(ROOT/rel) == expected, (name, rel)
    terminal = json.loads((ROOT/'A5_TERMINAL.json').read_text())
    assert terminal['name'] == 'pt-oit8718w' and terminal['state'] == 'SUCCEEDED'
    states = [s for s in json.loads((ROOT/'INPUTS.json').read_text())['states']
              if s['episode_rank'] == 1 and s['rollout_phase'] == 'early']
    ids = {str(s['id']) for s in states}
    assert len(ids) == 12
    for s in states:
        assert digest(Path(s['file'])) == s['observation_sha256']
    masks = json.loads((ROOT/'skip_schedule.json').read_text())
    raw_all, coarse_all, checks_all, summary = [], [], [], []
    runtimes, raw_by, coarse_by, evidence_hashes = {}, {}, {}, {}
    for attempt in ATTEMPTS:
        parent = ROOT/'attempts'/attempt
        statuses = {s['method']: s for s in json.loads((parent/'method_status.json').read_text())}
        reference = np.load(parent/'eager_full'/'actions.npz', allow_pickle=False)
        inventory = set()
        for method in EXPECTED[attempt]:
            s = statuses[method]
            assert s['complete'] and s['returncode'] == 0, (attempt, method)
            d = parent/method
            assert not (d/'FAILURE.json').exists()
            complete = json.loads((d/'COMPLETE.json').read_text())
            runtime = json.loads((d/'runtime_config.json').read_text())
            raw = read_csv(d/'latency_results.csv')
            coarse = read_csv(d/'action_latency_results.csv')
            checks = read_csv(d/'numerical_checks.csv')
            assert complete['samples'] == len(raw) == 60
            assert complete['coarse_samples'] == len(coarse) == 24
            assert complete['numerical_checks'] == len(checks)
            for rows, repeats in ((raw, 5), (coarse, 2)):
                assert {(r['state_id'], int(r['repeat'])) for r in rows} == {
                    (i, rep) for i in ids for rep in range(repeats)}
                assert all(r['method'] == method for r in rows)
            assert all(c['finite'] == 'True' and c['shape'] == '[32, 14]' for c in checks)
            paired = [c for c in checks if c['check'] == 'paired_full_eager']
            assert len(paired) == 12 and {c['state_id'] for c in paired} == ids
            actions = np.load(d/'actions.npz', allow_pickle=False)
            assert set(actions.files) == set(reference.files) == ids
            for c in paired:
                output, ref = actions[c['state_id']], reference[c['state_id']]
                assert output.shape == ref.shape == (32, 14) and np.isfinite(output).all()
                delta = output.astype(np.float64)-ref.astype(np.float64)
                for key, actual in [('max_abs', np.max(np.abs(delta))),
                                    ('mean_abs', np.mean(np.abs(delta))),
                                    ('rmse', np.sqrt(np.mean(delta**2)))]:
                    assert np.isclose(actual, float(c[key]), rtol=2e-6, atol=1e-8), (method, key)
            if runtime['variant'] == 'full':
                assert runtime['numerically_valid_full']
                assert all(float(c['max_abs']) <= .25 and float(c['rmse']) <= .02 for c in paired)
            if method == 'eager_full':
                bridge = [c for c in checks if c['check'] == 'adapter_vs_original']
                zero = [c for c in checks if 'zero_skip' in c['check']]
                assert len(bridge) == 12 and len(zero) == 2
                assert all(float(c['max_abs']) == 0 for c in bridge+zero)
            if 'graph' in runtime['execution_mode']:
                fresh = [c for c in checks if c['check'].startswith('fresh_')]
                assert {c['check'] for c in fresh} == {'fresh_noise', 'fresh_observation'}
                assert all(float(c['max_abs']) <= .25 and float(c['rmse']) <= .02 for c in fresh)
                assert runtime['capture_count'] >= 1
            assert runtime['H'] == 32 and runtime['N'] == 10 and runtime['sigma_shift'] == 5
            assert runtime['dtype'] == 'bfloat16' and 'H100' in runtime['gpu']
            assert runtime['warmup_per_state'] >= 3 and runtime['repetitions'] == 5
            assert runtime['graph_breaks'] == {}
            assert runtime['dynamo_before_timing'] == runtime['dynamo_after_timing']
            assert runtime['benchmark_sha256'] == digest(ROOT/'benchmark.py')
            assert runtime['runtime_sha256'] == digest(ROOT/'runtime.py')
            assert runtime['source_manifest_sha256'] == digest(ROOT/'source_manifest.json')
            mask = masks[f"{runtime['requested_skip_fraction']:g}"]['mask_step_by_layer']
            assert len(mask) == 10 and all(len(row) == 30 for row in mask) and not any(mask[0])
            n = sum(map(sum, mask))
            assert runtime['skipped_invocations'] == n and runtime['total_invocations'] == 300
            assert runtime['full_invocations'] == 300-n
            assert np.isclose(runtime['eligible_skip_fraction'], n/270)
            assert np.isclose(runtime['actual_skip_fraction'], n/300)
            assert runtime['cache_reads'] == (n if runtime['variant'] == 'cached' else 0)
            assert runtime['cache_updates'] == (300-n if runtime['variant'] == 'cached' else 0)
            if n:
                assert all(0 < sum(row) < 30 for row in mask[1:])
            inventory.add(runtime['gpu_inventory'])
            key = f'{attempt}/{method}'
            runtimes[key] = runtime
            raw_by[key], coarse_by[key] = raw, coarse
            raw_all += [dict(attempt=attempt, **r) for r in raw]
            coarse_all += [dict(attempt=attempt, **r) for r in coarse]
            checks_all += [dict(attempt=attempt, **r) for r in checks]
            wall, median, p90 = metrics(raw, 'wall_ms')
            action, amedian, ap90 = metrics(coarse, 'action_dit_ms')
            compile_line = next((line for line in runtime['compile_times'].splitlines()
                                 if line.startswith('_compile.compile_inner,')), None)
            compile_s = sum(float(v) for v in compile_line.split(',')[1:]) if compile_line else 0.
            summary.append(dict(attempt=attempt, method=method, mode=runtime['execution_mode'],
                variant=runtime['variant'], samples=60, coarse_samples=24,
                **{k: runtime[k] for k in ['requested_skip_fraction', 'eligible_skip_fraction',
                    'actual_skip_fraction', 'skipped_invocations', 'total_invocations', 'full_invocations',
                    'cache_reads', 'cache_updates']},
                wall_mean_ms=wall, wall_median_ms=median, wall_p90_ms=p90,
                action_mean_ms=action, action_median_ms=amedian, action_p90_ms=ap90,
                instrumented_wall_mean_ms=metrics(coarse, 'instrumented_wall_ms')[0],
                max_action_error=max(float(c['max_abs']) for c in paired),
                mean_abs_action_error=float(np.mean([float(c['mean_abs']) for c in paired])),
                mean_state_rmse=float(np.mean([float(c['rmse']) for c in paired])),
                max_state_rmse=max(float(c['rmse']) for c in paired),
                valid_full=runtime['numerically_valid_full'], setup_warmup_seconds=runtime['setup_warmup_seconds'],
                dynamo_compile_inner_seconds=compile_s, capture_setup_seconds=runtime['capture_seconds'],
                capture_count=runtime['capture_count'],
                setup_peak_allocated_gib=runtime['setup_peak_allocated_bytes']/2**30,
                setup_peak_reserved_gib=runtime['setup_peak_reserved_bytes']/2**30,
                steady_peak_allocated_gib=runtime['steady_peak_allocated_bytes']/2**30,
                steady_peak_reserved_gib=runtime['steady_peak_reserved_bytes']/2**30))
            for filename in ['COMPLETE.json', 'runtime_config.json', 'latency_results.csv',
                             'action_latency_results.csv', 'numerical_checks.csv', 'actions.npz', 'CONFIG.yaml']:
                path = d/filename
                evidence_hashes[str(path.relative_to(ROOT))] = digest(path)
        assert len(inventory) == 1, 'Do not pool different GPUs within an attempt'
    assert len(summary) == 18 and len(raw_all) == 1080 and len(coarse_all) == 432
    for field in ['timesteps', 'deltas', 'assets', 'torch', 'cuda', 'cudnn']:
        assert len({json.dumps(v[field], sort_keys=True) for v in runtimes.values()}) == 1, field
    by = {(r['attempt'], r['method']): r for r in summary}
    for attempt in ATTEMPTS:
        candidates = [r for r in summary if r['attempt'] == attempt and r['valid_full']]
        strong = min(candidates, key=lambda r: r['wall_mean_ms'])
        assert strong['method'] == 'compile_graph_full'
        for r in (r for r in summary if r['attempt'] == attempt):
            full = by[attempt, r['mode']+'_full']
            r['speedup_vs_same_mode_full'] = full['wall_mean_ms']/r['wall_mean_ms']
            r['speedup_vs_eager'] = by[attempt, 'eager_full']['wall_mean_ms']/r['wall_mean_ms']
            r['speedup_vs_strong'] = strong['wall_mean_ms']/r['wall_mean_ms']
            r['wall_reduction_vs_same_mode_full_pct'] = 100*(1-r['wall_mean_ms']/full['wall_mean_ms'])
            r['action_speedup_vs_same_mode_full'] = full['action_mean_ms']/r['action_mean_ms']
    write_csv('latency_results.csv', raw_all)
    write_csv('action_latency_results.csv', coarse_all)
    write_csv('numerical_checks.csv', checks_all)
    write_csv('summary.csv', summary)
    dump('runtime_config.json', dict(allocation_policy='Never pool allocations; use attempt and method jointly', methods=runtimes))

    # State-paired differences expose spread without claiming repeated allocation trials.
    comparisons = []
    for attempt, mode in zip(ATTEMPTS, ['eager', 'compile_graph']):
        for fraction in [25, 50, 75]:
            for comparison, base_name, candidate_name in [
                ('full_minus_cached', f'{mode}_full', f'{mode}_cached_{fraction}'),
                ('cached_minus_bypass', f'{mode}_cached_{fraction}', f'{mode}_bypass_{fraction}')]:
                for metric, collection in [('wall_ms', raw_by), ('action_dit_ms', coarse_by)]:
                    def per_state(method):
                        rows = collection[f'{attempt}/{method}']
                        return np.array([np.mean([float(r[metric]) for r in rows if r['state_id'] == i]) for i in sorted(ids)])
                    differences = per_state(base_name)-per_state(candidate_name)
                    comparisons.append(dict(attempt=attempt, mode=mode, nominal_skip=fraction,
                        comparison=comparison, metric=metric, mean_difference_ms=float(differences.mean()),
                        min_state_difference_ms=float(differences.min()), max_state_difference_ms=float(differences.max()),
                        positive_states=int((differences > 0).sum()), states=12))
    write_csv('paired_differences.csv', comparisons)

    for metric, filename, ylabel in [('wall_mean_ms', 'wall_latency.png', 'Full model-call wall latency (ms)'),
                                     ('action_mean_ms', 'action_latency.png', 'Action loop elapsed (ms)')]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for ax, attempt, mode in zip(axes, ATTEMPTS, ['eager', 'compile_graph']):
            full = by[attempt, f'{mode}_full']
            for variant in ['bypass', 'cached']:
                rows = [by[attempt, f'{mode}_{variant}_{f}'] for f in [25, 50, 75]]
                ax.plot([0]+[100*r['actual_skip_fraction'] for r in rows],
                        [full[metric]]+[r[metric] for r in rows], marker='o', label=variant)
            ax.axhline(full[metric], color='gray', linestyle=':', label='Same-mode Full')
            if mode == 'eager':
                ax.axhline(by[attempt, 'compile_graph_full'][metric], color='black', linestyle='--', label='Compile+Graph Full')
            ax.set(xlabel='Actual skipped block invocations (%)', ylabel=ylabel,
                   title=f'{mode} / {attempt}')
            ax.grid(alpha=.25)
            ax.legend()
        fig.tight_layout()
        fig.savefig(ROOT/filename, dpi=180)
        fig.savefig(ROOT/filename.replace('.png', '.svg'))
        plt.close(fig)

    report = ['# Fast-WAM Action-DiT block skipping feasibility audit', '',
        '**GO for a subsequent BAC residual-error / adaptive-scheduling audit.** '
        'Compile+Graph cached residuals reduce full model-call wall latency from **95.122 ms to 71.172 ms '
        '(25.18% reduction, 1.337×)** at 75% eligible skips (203/300 total calls). '
        'At 50% eligible skips, the reduction is **20.22% (1.253×)**. '
        'These are fixed-schedule performance results, not a deployment recommendation or success-rate result.', '',
        '## Allocation and measurement scope', '',
        '- **a4_01e02 / pt-f8tcebyi:** four Full modes and six Eager skip methods completed. '
        'The job then failed before strong-mode skip data was produced; termination cause remains unconfirmed.',
        '- **a5_01e02_recovery / pt-oit8718w:** SUCCEEDED; Full Eager, Full Compile+Graph and all six '
        'Compile+Graph skip methods completed. See [terminal evidence](A5_TERMINAL.json).',
        '- Two different H100 80GB GPUs, both driver 580.95.05, PyTorch 2.7.1+cu128, CUDA 12.8, cuDNN 90701; '
        '1 GPU / 8 CPU / 128 GiB per job. GPU UUIDs are in [runtime_config.json](runtime_config.json). '
        '**Ratios always use a Full baseline from the same allocation.** Results are not pooled across GPUs.',
        '- Same 12 frozen RoboTwin states, prompts, observations, proprioception and initial noise; '
        'BF16, H=32, N=10, sigma shift=5, 30 blocks, output shape [32,14]. '
        'Three warmups per state, five synchronized wall repetitions (60/method), two separate coarse '
        'action repetitions (24/method). State order is shuffled in each wall repetition.',
        '- Compile optimizes the original action denoiser with fullgraph=True/dynamic=False and '
        'triton.cudagraphs=False. Explicit CUDA Graph captures all ten action steps and scheduler updates. '
        'Video prefill, text encoder, Image VAE and original scheduler math remain unchanged. '
        'Whole-model fullgraph is not assumed. Full model wall includes CPU action return and excludes '
        'simulator, upstream camera processing and cold model loading.',
        '- Action elapsed includes scheduler work and Graph live-input copies; it is broader than the historical '
        'denoiser-only 252.219 ms. Instrumented wall is saved separately and is never substituted for normal wall.', '',
        '## Phase A: Full baselines', '',
        '| Attempt | Method | Wall mean | Median | P90 | Action mean | Speedup vs Eager | Max action error |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        if r['variant'] == 'full':
            report.append(f"| {r['attempt']} | {r['method']} | {r['wall_mean_ms']:.3f} | {r['wall_median_ms']:.3f} | {r['wall_p90_ms']:.3f} | {r['action_mean_ms']:.3f} | {r['speedup_vs_eager']:.3f}× | {r['max_action_error']:.6g} |")
    report += ['', 'All latency values are milliseconds. **Compile+Graph is the fastest valid Full mode in '
        'the a4 four-way comparison (94.436 ms, 3.285× Eager)** and revalidates at 95.122 ms in a5. '
        'Full Eager reproduces historical 305.457 ms at 310.230 ms (+1.56%) and 313.593 ms (+2.66%). '
        'The allocation/reservation and driver environment differ from the historical job; this modest drift '
        'is disclosed rather than using the historical timing as a speedup denominator. '
        'The a5 Eager coarse instrumented wall is 299.299 ms versus normal wall 313.593 ms, showing '
        'run-to-run / instrumentation variation; these separate passes are not an additive decomposition.', '',
        '## Phase B: whole-block skipping', '',
        'The first step executes every block. The 270 remaining eligible calls use fixed, distributed '
        'layer×step masks from [skip_schedule.json](skip_schedule.json). Bypass and cached use identical masks; '
        'no scheduler step is removed. Bypass skips all block tensor work. Cached stores `output-input` '
        'after each executed block and adds its latest residual when skipped; cache is reset per model call.', '',
        '| Eligible target | Actual eligible | Actual total | Full calls | Cached reads | Cached updates |',
        '|---:|---:|---:|---:|---:|---:|',
        '| 0% | 0/270 | 0/300 (0%) | 300 | 0 | 0 (Full) |',
        '| 25% | 68/270 | 68/300 (22.67%) | 232 | 68 | 232 |',
        '| 50% | 135/270 | 135/300 (45.00%) | 165 | 135 | 165 |',
        '| 75% | 203/270 | 203/300 (67.67%) | 97 | 203 | 97 |', '']
    for attempt, mode in zip(ATTEMPTS, ['eager', 'compile_graph']):
        report += [f'### {mode} — {attempt}', '',
            '| Method | Wall mean | Median | P90 | Action mean | Action median | Action P90 | Wall speedup vs same-mode Full |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for name in [f'{mode}_full'] + SKIPS(mode):
            r = by[attempt, name]
            report.append(f"| {name} | {r['wall_mean_ms']:.3f} | {r['wall_median_ms']:.3f} | {r['wall_p90_ms']:.3f} | {r['action_mean_ms']:.3f} | {r['action_median_ms']:.3f} | {r['action_p90_ms']:.3f} | {r['speedup_vs_same_mode_full']:.3f}× |")
        report.append('')
    report += ['![Full model wall latency](wall_latency.png)', '', '![Action elapsed](action_latency.png)', '',
        '## Phase C: interpretation and limits', '',
        '**At 50% eligible skipping (45% of total calls):** Eager cached reduces Action elapsed '
        '253.042 → 145.524 ms (1.739×), and full wall 310.230 → 202.910 ms (1.529×, 34.59% reduction). '
        'Compile+Graph cached reduces Action elapsed 37.730 → 21.284 ms (1.773×), '
        'and full wall 95.122 → 75.892 ms (1.253×, 20.22% reduction). '
        'Thus both execution modes benefit, but the whole-model gain is smaller after execution optimization.', '',
        '**Cache overhead:** the following are measured cached-minus-bypass differences at equal masks, '
        'not isolated kernel costs. Methods run sequentially in separate processes. '
        'The negative full-wall delta at 50% does not establish that caching is faster than bypass.', '',
        '| Mode | Eligible target | Cached − bypass wall (ms) | Cached − bypass Action (ms) |',
        '|---|---:|---:|---:|']
    for attempt, mode in zip(ATTEMPTS, ['eager', 'compile_graph']):
        for f in [25, 50, 75]:
            b, c = by[attempt, f'{mode}_bypass_{f}'], by[attempt, f'{mode}_cached_{f}']
            report.append(f"| {mode} | {f}% | {c['wall_mean_ms']-b['wall_mean_ms']:+.3f} | {c['action_mean_ms']-b['action_mean_ms']:+.3f} |")
    report += ['', 'At 50%, Eager cached retains 96.5% of the wall reduction seen with bypass. '
        'In Compile+Graph the Action differences are only 0.012–0.058 ms across the three schedules, '
        'while whole-wall differences range from −0.950 to +2.484 ms. '
        'This supports low measured cache-path overhead in this static compiled/captured workload; '
        'it does not isolate memory traffic, fusion, host scheduling or measurement drift.', '',
        '**Variability:** [paired_differences.csv](paired_differences.csv) gives same-state mean differences '
        'and their observed range across the 12 states. These are descriptive ranges, not confidence intervals '
        'over independent deployments or allocations. Five repeats/state and one allocation per skip mode '
        'do not establish general hardware variability.', '']
    for f in [25, 50, 75]:
        c = next(x for x in comparisons if x['mode'] == 'compile_graph' and x['nominal_skip'] == f
                 and x['comparison'] == 'full_minus_cached' and x['metric'] == 'wall_ms')
        report.append(f"- Compile+Graph cached {f}%: Full-minus-cached state-mean wall range "
                      f"{c['min_state_difference_ms']:.3f}–{c['max_state_difference_ms']:.3f} ms; "
                      f"positive for {c['positive_states']}/12 states.")
    report += ['', '**Bottlenecks:** the large Eager→Compile/Graph improvements establish execution-mode '
        'sensitivity; they do not uniquely attribute time to launch overhead or host scheduling. '
        'There is no new profiler/timeline evidence here to separate GPU compute, launch gaps and memory '
        'operations. No subtraction of the historical 73.4 ms kernel sum from wall/coarse elapsed is used. '
        'Upstream components stay unchanged, so reducing only the action loop has a diminishing whole-model return.', '',
        '**Compared with Video-KV pruning:** previous cached60/cached30 took 313.188/315.549 ms versus '
        '305.457 ms Full and did not accelerate inference. Whole-block residual reuse gives a measured '
        '20–25% further wall reduction on top of Compile+Graph. It is a more promising performance target '
        'under this fixed workload, although the historical absolute times are from another allocation.', '',
        '**Decision:** the ≥10% wall-reduction screening threshold was recorded before these results. '
        'The 50% and 75% cached cases exceed it against the same-allocation strong Full baseline. '
        '**GO for residual-error analysis, then ACS/BUA and closed-loop SR validation as separate future work.** '
        'The 25% case is just above the threshold (10.85%) and is not the sole basis for the decision. '
        'Static schedule specialization is a latency ceiling: adaptive decisions and new schedule compilation '
        'could add overhead. This audit neither implements full BAC nor claims preserved closed-loop success.', '',
        '## Numerical validation', '',
        'All actions are finite with shape [32,14]. Graph Full equals Eager exactly; compiled Full max '
        'absolute error is 0.03125 and max per-state RMSE is 0.00620449, below the provisional '
        'max_abs≤0.25 / RMSE≤0.02 gate. This gate is for numerical baseline eligibility, not task quality. '
        'Each optimized mode is compared to the same-allocation Full Eager on identical frozen inputs. '
        'Saved action arrays were independently checked against the numerical CSV during finalization.', '',
        '| Attempt | Method | Max abs | Mean abs | Mean state RMSE | Max state RMSE |',
        '|---|---|---:|---:|---:|---:|']
    for r in summary:
        report.append(f"| {r['attempt']} | {r['method']} | {r['max_action_error']:.6g} | {r['mean_abs_action_error']:.6g} | {r['mean_state_rmse']:.6g} | {r['max_state_rmse']:.6g} |")
    report += ['', 'Cached outputs have substantially less deviation than bypass but are not equivalent to Full. '
        'High-skip cached error is material and is not monotonic with skip fraction. No schedule was selected '
        'by error or searched for quality. Per-state results are in [numerical_checks.csv](numerical_checks.csv).', '',
        'Original-versus-adapted Eager is exact for all 12 states; zero-skip bypass/cached agree exactly '
        'on the tested real state. Graph copies every live tensor before replay; changed-noise and '
        'changed-observation probes pass against eager execution of the same variant. Every timed output '
        'also equals its own warmup reference, including after other states, checking cross-call cache isolation.', '',
        '## Setup, compiler diagnostics and memory', '',
        'All methods completed without recorded Dynamo graph breaks; compiler counters are unchanged '
        'across steady-state timing. Full compilation uses one graph, each compiled skip schedule uses '
        'ten specialized graphs. New CUDA Graph signatures during timing are rejected. '
        'No warmup/compile/capture cost enters the latency tables.', '',
        '**The capture-setup timer includes static buffer cloning, stream warmup (including compilation), '
        'synchronization and capture. It is not pure CUDA capture time.** Dynamo compile-inner time '
        'overlaps setup and capture-setup; these columns must not be added. Disk compiler cache is shared '
        'within an attempt, so setup durations are not controlled cold-compile comparisons. '
        'Full detailed compiler metrics and setup/steady memory peaks are in runtime_config.json.', '',
        '| Attempt | Method | Setup/warmup s | Dynamo compile-inner s | Capture-setup s | Setup peak allocated GiB | Steady peak allocated GiB | Steady reserved GiB |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        report.append(f"| {r['attempt']} | {r['method']} | {r['setup_warmup_seconds']:.3f} | {r['dynamo_compile_inner_seconds']:.3f} | {r['capture_setup_seconds']:.3f} | {r['setup_peak_allocated_gib']:.3f} | {r['steady_peak_allocated_gib']:.3f} | {r['steady_peak_reserved_gib']:.3f} |")
    report += ['', '## Code audit, failures and reproducibility', '',
        'See [CODE_AUDIT.md](CODE_AUDIT.md) for model structure, full forward path, prefill boundaries, '
        'existing compile support, dynamic-shape risks and cache state analysis. '
        'The source/config snapshot has 82 hashed files, from inference_breakdown_20261015_v1/source; '
        'parent HEAD is recorded, but snapshot hashes identify the actual code. '
        'No production source, checkpoint, H/N, learned modules, prior Video-KV or SR outputs are changed. '
        'Experimental benchmark entry points require `--enable-block-skipping-audit`.', '',
        'a1 failed before measurements because system cuDNN 9.3 components mixed with bundled 9.7.1. '
        'The worker now prioritizes bundled cuDNN while keeping host libcuda ahead of CUDA compatibility '
        'libraries; preflight checks CUDA and cuDNN 90701. a2 was replaced while pending, a3 is suspended, '
        'and a4 failed after its ten measured groups. These failures are not evidence of compile/graph '
        'incompatibility. a5 completed the missing six groups; no required measurement remains missing.', '',
        'To reproduce all 16 distinct configurations on an allocated H100 worker with the recorded '
        'image, two AFS mounts and assets, choose a **new attempt name**:', '',
        '```bash',
        'timeout --signal=TERM --kill-after=60s 10800 bash \\',
        '  /data/code/FastWAM/audit_runs/action_block_skipping_20261018_v1/worker.sh repro_full_01',
        '```', '',
        'The worker sets driver/cuDNN paths, verifies manifests, runs semantic tests, then invokes '
        '`run_audit.py --enable-block-skipping-audit --attempt repro_full_01`. '
        'Use `worker_recovery.sh repro_strong_01` for the two-baseline/six-skip recovery scope. '
        'Existing attempt directories are rejected. `submit_a5_01e02_recovery.sh` and '
        '`submission_plan_a5_01e02_recovery.json` preserve the exact executed resource configuration; '
        'submitting another billable job requires authorization.', '',
        'To regenerate this combined analysis from the preserved completed attempts (CPU only):', '',
        '```bash',
        'PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/fastwam-audit-mpl \\',
        '  /data/code/FastWAM/.venv/bin/python \\',
        '  /data/code/FastWAM/audit_runs/action_block_skipping_20261018_v1/finalize.py',
        '```', '',
        '## Deliverables and coverage', '',
        '- [latency_results.csv](latency_results.csv): 1,080 wall samples, keyed by attempt/method/state/repeat.',
        '- [summary.csv](summary.csv): 18 measured groups (16 distinct configurations plus two recovery Full repeats).',
        '- [action_latency_results.csv](action_latency_results.csv): 432 coarse samples; instrumented wall retained.',
        '- [numerical_checks.csv](numerical_checks.csv), per-method `actions.npz`: paired output checks and fresh replay probes.',
        '- [skip_schedule.json](skip_schedule.json): all full layer×step masks; read/update counts in summary.',
        '- [runtime_config.json](runtime_config.json): full hardware/model/compiler/source metadata by allocation/method.',
        '- PNG/SVG wall and Action plots, [paired_differences.csv](paired_differences.csv), '
        '[FINAL_VERIFICATION.json](FINAL_VERIFICATION.json), [COMPLETION_AUDIT.md](COMPLETION_AUDIT.md).',
        '- `runtime.py`, `benchmark.py`, `run_audit.py`, `worker.sh`, recovery scripts and `finalize.py`: reproducible code.', '',
        'Existing per-attempt data and reports remain intact. The root report supersedes the earlier preparation '
        'status retained in PREPARATION_REPORT.md. No training, adaptive BAC implementation or closed-loop rollout '
        'is part of this completed feasibility audit.', '']
    (ROOT/'REPORT.md').write_text('\n'.join(report))
    dump('FINAL_VERIFICATION.json', dict(status='measured_artifacts_verified',
        completed_groups=18, distinct_configurations=16, wall_samples=1080, coarse_samples=432,
        numerical_checks=len(checks_all), state_ids=sorted(ids), missing_required_methods=[],
        manifests_verified=manifests, terminal_job='pt-oit8718w', terminal_state='SUCCEEDED',
        checks=['source/input hashes', 'per-method successful exit and completion',
                'all state/repeat combinations', 'independent saved-action deviation calculation',
                'finite/shape/Full numerical gates', 'fresh-noise/observation replay gates',
                'adapter and zero-skip identity', 'no recorded graph breaks or timing recompilation',
                'same GPU within each attempt', 'fixed schedules and exact invocation counts'],
        evidence_sha256=evidence_hashes))
    print('Verified 18 measured groups, 1080 wall samples, 432 coarse samples; report regenerated.')


if __name__ == '__main__':
    main()
