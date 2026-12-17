"""Aggregate only completed measured methods; report missing/failing methods explicitly."""
import csv
import json
from pathlib import Path
import sys

import numpy as np


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    statuses = json.loads((out/'method_status.json').read_text())
    results = []; latency = []; coarse = []; checks = []; runtimes = {}
    for status in statuses:
        folder = out/status['method']
        if not (folder/'COMPLETE.json').exists():
            continue
        raw = read_csv(folder/'latency_results.csv')
        part = read_csv(folder/'action_latency_results.csv')
        numerical = read_csv(folder/'numerical_checks.csv')
        runtime = json.loads((folder/'runtime_config.json').read_text())
        assert len(raw) == 60 and len(part) == 24
        assert len(set((r['state_id'], r['repeat']) for r in raw)) == 60
        assert all(sum(r['state_id']==state for r in raw)==5 for state in {r['state_id'] for r in raw})
        latency += raw; coarse += part; checks += numerical; runtimes[status['method']] = runtime
        wall = np.array([float(r['wall_ms']) for r in raw]); action = np.array([float(r['action_dit_ms']) for r in part])
        paired = [r for r in numerical if r['check'] == 'paired_full_eager']
        results.append(dict(method=status['method'], mode=runtime['execution_mode'], variant=runtime['variant'],
            requested_skip_fraction=runtime['requested_skip_fraction'],
            **{k:runtime[k] for k in ['eligible_skip_fraction','actual_skip_fraction','skipped_invocations',
                                    'total_invocations','full_invocations','cache_reads','cache_updates']},
            samples=len(raw), wall_mean_ms=float(wall.mean()), wall_median_ms=float(np.median(wall)),
            wall_p90_ms=float(np.percentile(wall,90)), action_mean_ms=float(action.mean()),
            action_median_ms=float(np.median(action)), action_p90_ms=float(np.percentile(action,90)),
            instrumented_wall_mean_ms=float(np.mean([float(r['instrumented_wall_ms']) for r in part])),
            max_action_error=max(float(r['max_abs']) for r in paired),
            mean_state_rmse=float(np.mean([float(r['rmse']) for r in paired])),
            valid_full=runtime['numerically_valid_full'], setup_warmup_seconds=runtime['setup_warmup_seconds'],
            capture_seconds=runtime['capture_seconds'],
            peak_allocated_gib=runtime['steady_peak_allocated_bytes']/2**30,
            peak_reserved_gib=runtime['steady_peak_reserved_bytes']/2**30))
    by_name = {r['method']:r for r in results}
    eager = by_name['eager_full']; strong = min((r for r in results if r['valid_full']), key=lambda x:x['wall_mean_ms'])
    for row in results:
        row['speedup_vs_eager'] = eager['wall_mean_ms']/row['wall_mean_ms']
        row['speedup_vs_strong'] = strong['wall_mean_ms']/row['wall_mean_ms']
    write_csv(out/'latency_results.csv', latency); write_csv(out/'action_latency_results.csv', coarse)
    write_csv(out/'numerical_checks.csv', checks); write_csv(out/'summary.csv', results)
    (out/'runtime_config.json').write_text(json.dumps(runtimes,indent=2)+'\n')
    modes = sorted({r['mode'] for r in results if r['variant'] != 'full'})
    for metric, filename, ylabel in [('wall_mean_ms','wall_latency.png','Model-call wall latency (ms)'),
                                     ('action_mean_ms','action_latency.png','Action loop elapsed (ms)')]:
        fig, axes = plt.subplots(1, len(modes), figsize=(7*len(modes),4.5), squeeze=False)
        for ax, mode in zip(axes[0], modes):
            for variant in ['bypass','cached']:
                rows = sorted([r for r in results if r['mode']==mode and r['variant']==variant],key=lambda x:x['actual_skip_fraction'])
                baseline = by_name[f'{mode}_full']
                ax.plot([0]+[100*r['actual_skip_fraction'] for r in rows], [baseline[metric]]+[r[metric] for r in rows],
                        marker='o', label=variant)
            ax.axhline(strong[metric], linestyle='--', color='black', label='Strong Full')
            ax.set(xlabel='Actual block skip fraction (%)', ylabel=ylabel, title=mode)
            ax.legend(); ax.grid(alpha=.25)
        fig.tight_layout(); fig.savefig(out/filename,dpi=180); plt.close(fig)
    report = ['# Action-DiT block skipping latency audit', '',
        f"Strongest numerically valid Full: **{strong['method']}**, {strong['wall_mean_ms']:.3f} ms model wall; "
        f"{strong['speedup_vs_eager']:.3f}× versus measured Eager.", '',
        'H100, BF16, H=32, N=10, sigma shift=5; 30 blocks. Same 12 frozen RoboTwin states as the previous audit. '
        'Each method has three warmups per state and five synchronized measurements per state. '
        'Action elapsed is measured separately in two coarse repetitions per state. Compilation and capture are excluded from timing.', '',
        'Optimization scope: the ten-step action loop. Video prefill, text encoder and Image VAE remain eager. '
        'Action-loop timing includes scheduler updates; Graph also includes current-input copies. '
        'This scope is slightly broader than the previous denoiser-only 252.219 ms. '
        'Model wall covers the full original model-call boundary and CPU action return.', '',
        '| Method | Wall mean | Median | P90 | Action elapsed | vs Eager | vs strong | Max action error |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in results:
        report.append(f"| {r['method']} | {r['wall_mean_ms']:.3f} | {r['wall_median_ms']:.3f} | {r['wall_p90_ms']:.3f} | {r['action_mean_ms']:.3f} | {r['speedup_vs_eager']:.3f}× | {r['speedup_vs_strong']:.3f}× | {r['max_action_error']:.6g} |")
    report += ['', 'All latency values are milliseconds. Bypass/cached errors describe numerical change, not deployment quality.', '',
        '| Method | Eligible skip | Skipped / 300 | Full calls | Cache reads | Cache updates |',
        '|---|---:|---:|---:|---:|---:|']
    for r in results:
        report.append(f"| {r['method']} | {100*r['eligible_skip_fraction']:.3f}% | {r['skipped_invocations']} | {r['full_invocations']} | {r['cache_reads']} | {r['cache_updates']} |")
    report += ['', '![Wall latency](wall_latency.png)', '', '![Action latency](action_latency.png)', '',
        f"Eager reproduction: {eager['wall_mean_ms']:.3f} ms versus historical 305.457 ms "
        f"({100*(eager['wall_mean_ms']/305.457-1):+.2f}%). "
        'Different allocations and software/driver details must be considered; GPU UUID and full configuration are recorded per method.', '']
    for mode in modes:
        full = by_name[f'{mode}_full']; b=by_name.get(f'{mode}_bypass_50'); c=by_name.get(f'{mode}_cached_50')
        if b and c:
            report += [f"At 50% eligible skips (135/300 = 45% total), {mode}: bypass saves "
                f"{full['wall_mean_ms']-b['wall_mean_ms']:.3f} ms model wall; cached saves "
                f"{full['wall_mean_ms']-c['wall_mean_ms']:.3f} ms. Cached Action-DiT speedup is "
                f"{full['action_mean_ms']/c['action_mean_ms']:.3f}×, full model speedup "
                f"{full['wall_mean_ms']/c['wall_mean_ms']:.3f}×. Residual caching costs "
                f"{c['wall_mean_ms']-b['wall_mean_ms']:+.3f} ms relative to bypass.", '']
    cached = [r for r in results if r['variant']=='cached' and r['mode']==strong['mode']]
    missing = [s['method'] for s in statuses if not s['complete']]
    if len(cached)==3:
        best = min(cached,key=lambda x:x['wall_mean_ms']); saving=1-best['wall_mean_ms']/strong['wall_mean_ms']
        verdict = 'GO' if saving >= .10 else 'NO-GO'
        report += [f"**{verdict} under a prespecified 10% wall-reduction screening criterion:** best strong-mode cached path "
            f"{best['method']} saves {100*saving:.2f}% versus strong Full. "
            + ('Next: residual-error audit, ACS/BUA and closed-loop SR validation.' if verdict=='GO' else
               'Prioritize execution optimization before investing in adaptive caching.'), '']
    else:
        report += ['**Recommendation unresolved:** strong-mode cached measurements are incomplete; Eager-only gains do not establish a GO.', '']
    report += ['Historical Video-KV pruning achieved 313.188/315.549 ms versus 305.457 ms Full (no speedup). '
        'Whole-block removal must be assessed against the current strong Full values above, not those historical absolute times. '
        'No new profiler/timeline attribution is inferred here: kernel sums cannot be subtracted from wall time to identify CPU overhead. '
        'Graph/Eager differences are empirical evidence of execution-mode sensitivity, not a unique bottleneck diagnosis.', '',
        'Numerical acceptance for optimized Full requires matching shape, finite outputs, per-state max absolute error ≤0.25 '
        'and RMSE ≤0.02 in normalized actions. These are explicit provisional numerical gates, not a closed-loop SR guarantee. '
        'numerical_checks.csv preserves actual errors, including changed-noise and changed-observation replay checks. '
        'Cached residual is initialized by all 30 blocks on step one and discarded after each chunk; cache subtraction/addition is timed.', '',
        'Setup/warmup and capture duration, peak allocated/reserved memory, Dynamo counters and compile options are in runtime_config.json. '
        'Fullgraph compilation errors are preserved in individual FAILURE.json/logs; graph breaks during successful compiled calls are disallowed. '
        'No runtime compile or capture is accepted in steady-state measurements.', '']
    for status in statuses:
        if not status['complete']:
            failure = out/status['method']/'FAILURE.json'
            detail = json.loads(failure.read_text())['error'] if failure.exists() else status['reason'] or f"Exit code {status['returncode']}"
            report += [f"Incomplete/failed method `{status['method']}`: `{detail}`.", '']
    (out/'REPORT.md').write_text('\n'.join(report)+'\n')
    complete = not missing and len(cached)==3
    (out/('COMPLETE.json' if complete else 'PARTIAL.json')).write_text(json.dumps(dict(
        completed_methods=len(results), missing_methods=missing, all_required_measurements=complete),indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
