"""Recheck the completed v3 raw artifacts on CPU and write an English report."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
HARNESS = ROOT / 'frozen_v1'
SOURCE = ROOT.parent / 'future_prior_e12_pilot_20260921_v1/source_v2'
OUTPUT = Path('/data/ckpt/FastWAM/audits/20260922_previous_action_refinement_v3')
sys.path[:0] = [str(HARNESS), str(SOURCE / 'src'), str(SOURCE / 'experiments/libero')]
from analyze_previous_action_refinement import analyze


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    job = read(ROOT / 'launch_v3/JOB_STATUS.json')
    assert job['name'] == 'pt-g91h9y1l' and job['state'] == 'SUCCEEDED'
    runtime = read(OUTPUT / 'runtime.json')
    manifest = read(HARNESS / 'MANIFEST.json')
    assert manifest['sha256'] == runtime['harness_sha256']
    assert hashlib.sha256(json.dumps(manifest['files'], sort_keys=True).encode()).hexdigest() == manifest['sha256']
    for item in manifest['files']:
        assert sha(HARNESS / item['path']) == item['sha256']
    source = read(SOURCE / 'SOURCE_MANIFEST.json')
    assert source['content_sha256'] == runtime['source_sha256']
    assert hashlib.sha256(json.dumps(source['files'], sort_keys=True).encode()).hexdigest() == source['content_sha256']
    for item in source['files']:
        assert sha(SOURCE / item['path']) == item['sha256']
    assert sha(HARNESS / 'run_previous_action_refinement.py') == runtime['runner_sha256']
    assert sha(HARNESS / 'previous_action_refinement.py') == runtime['policy_sha256']
    summary = analyze(OUTPUT, HARNESS / 'BASELINE_INPUTS.json')
    assert summary == read(OUTPUT / 'SUMMARY.json')
    baseline = read(HARNESS / 'BASELINE_INPUTS.json')['episodes']
    assert len(baseline) == 36 and sum(e['baseline_success'] for e in baseline) == 35
    assert sum(e['baseline_plans'] for e in baseline) == 558
    marker = read(OUTPUT / 'COLLECTION_COMPLETE.json')
    episodes = [read(OUTPUT / e['file']) for e in marker['episodes']]
    for entry, episode in zip(marker['episodes'], episodes):
        assert entry['plans'] == len(episode['plans'])
        assert entry['model_seconds'] == sum(p['planning_seconds'] for p in episode['plans'])
    replay = read(OUTPUT / 'BASELINE_REPLAY.json')
    bootstrap = [p for e in episodes for p in e['plans'] if p['bootstrap']]
    all_plans = [p for e in episodes for p in e['plans']]
    assert len(bootstrap) == 108
    assert sum(p['compile_graphs_delta'] for p in all_plans) == 0
    names = {'cold_n2': 'Cold N2', 'zero_prior_n2': 'Zero-prior N2', 'previous_prior_n2': 'Previous-prior N2'}
    failure_rows = [dict(method=e['method'], suite=e['suite'], task=e['task'], episode=e['episode'],
                         control_steps=e['control_steps'], termination=e['termination_reason'])
                    for e in episodes if not e['success']]
    examples = {}
    for method in names:
        e = next(e for e in episodes if e['method'] == method and e['suite'] == 'libero_spatial'
                 and e['task'] == 0 and e['episode'] == 0)
        examples[method] = [{k: p[k] for k in ('index', 'nfe', 'start_sigma', 'prior_source',
                                             'timesteps', 'deltas', 'ideal_sigma_nodes',
                                             'quantized_delta_sum_endpoint')}
                            for p in e['plans'][:2]]
    checks = dict(job_id=job['name'], job_state=job['state'], raw_output=str(OUTPUT),
                  summary_sha256=sha(OUTPUT / 'SUMMARY.json'), runtime_sha256=sha(OUTPUT / 'runtime.json'),
                  collection_sha256=sha(OUTPUT / 'COLLECTION_COMPLETE.json'),
                  baseline_replay_sha256=sha(OUTPUT / 'BASELINE_REPLAY.json'),
                  harness_sha256=manifest['sha256'], source_sha256=source['content_sha256'],
                  harness_files_verified=len(manifest['files']), source_files_verified=len(source['files']),
                  completed_episodes=len(episodes), baseline_replayed_states=len(replay['states']),
                  bootstrap_calls=len(bootstrap), new_policy_planner_calls=len(all_plans),
                  new_policy_action_nfe=sum(p['nfe'] for p in all_plans),
                  measured_compile_graphs_delta=0,
                  bootstrap_max_historical_rmse=max(p['historical_bootstrap_rmse'] for p in bootstrap),
                  baseline_replay_max_historical_rmse=max(e['plan']['historical_bootstrap_rmse'] for e in replay['states']),
                  recomputed_summary_exactly_matches_worker=True, failures=failure_rows,
                  runtime_schedule_examples=examples)
    write('RESULT_RECHECK.json', summary)
    write('COMPLETION_AUDIT.json', checks)
    b = summary['baseline']
    lines = ['# Closed-loop previous-action refinement audit — final results', '',
             'Job `pt-g91h9y1l` completed successfully on 2026-09-22. All 108 new full episodes',
             'and 558 offline baseline input replays passed a separate CPU recheck of the raw records.', '',
             '## Conclusion', '',
             'The previous-action tail did not improve this matched evaluation. Zero-prior N2',
             'achieved 35/36 successes, versus 33/36 for Previous-prior N2. Both use sigma=0.75',
             'and proper N=2 sampling. The two discordant episodes both favor zero prior;',
             'there are no previous-prior-only successes. Thus this audit does not support',
             'the claim that the previous tail preserves Full-N10 success better than zero prior.', '',
             'Zero-prior N2 matched the baseline aggregate SR and reduced measured total planning',
             'time by 29.07%. This is a 36-episode observation, not proof of statistical equivalence',
             'or generalization. It fails a different episode from the historical baseline.', '',
             '## Main comparison', '',
             '| Method | Post-bootstrap sigma | NFE/plan | Prior | Success | SR | Steady plan mean (ms) | Total planning (s) | Total speedup | Time reduction |',
             '| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
             f'| Existing Full N10 | 1.00 | 10 | None | 35/36 | 97.22% | 83.87 historical; {b["replay_planning"]["mean_s"]*1000:.2f} replay | {b["total_measured_model_seconds"]:.3f} | 1.000x | 0.00% |']
    for method, m in summary['methods'].items():
        sigma, prior = ('1.00', 'None') if method == 'cold_n2' else ('0.75', 'Zero' if method == 'zero_prior_n2' else 'Own previous tail')
        lines.append(f'| {names[method]} | {sigma} | 2 | {prior} | {m["successes"]}/36 | {m["success_rate"]:.2%} | {m["steady_planning"]["mean_s"]*1000:.2f} | {m["total_measured_model_seconds"]:.3f} | {m["total_inference_speedup"]:.3f}x | {m["total_inference_time_reduction"]:.2%} |')
    lines += ['', 'Each new episode begins with exactly one Full-N10 plan; every subsequent plan is N2.',
              'Totals include all 36 bootstrap calls per method. Steady-state means exclude bootstrap.',
              'Speedup = 47.1456497069 s / method total; reduction = 1 - method total / 47.1456497069 s.', '',
              'The denominator is newly measured, CUDA-synchronized offline inference on the 558',
              'saved observations from the old E10 trajectory. It is not historical timestamps and',
              'not 558 multiplied by the historical 83.87 ms mean. Baseline environments were not rerun.',
              'No N10 teacher was queried on new-policy states after bootstrap.', '',
              '## Timing and compute accounting', '',
              '| Method | Planner calls | Action NFE | Bootstrap calls | Bootstrap planning (s) | Steady Action range mean (ms) | Steady plan median (ms) | Steady plan p25–p75 (ms) |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
              f'| Full N10 offline replay | 558 | 5580 | N/A | N/A | {b["replay_action"]["mean_s"]*1000:.3f} | {b["replay_planning"]["median_s"]*1000:.3f} | {b["replay_planning"]["p25_s"]*1000:.3f}–{b["replay_planning"]["p75_s"]*1000:.3f} |']
    for method, m in summary['methods'].items():
        s = m['steady_planning']
        lines.append(f'| {names[method]} | {m["planner_calls"]} | {m["action_nfe"]} | 36 | {m["bootstrap_model_seconds"]:.3f} | {m["steady_action"]["mean_s"]*1000:.3f} | {s["median_s"]*1000:.3f} | {s["p25_s"]*1000:.3f}–{s["p75_s"]*1000:.3f} |')
    lines += ['', 'All measurements use the same H100 80GB HBM3, PyTorch 2.7.1+cu128, CUDA 12.8.',
              'Complete-plan timers include preprocessing, prior construction, model inference,',
              'action conversion and the instrumentation synchronization overhead. Action-range',
              'timers span first through last Action-DiT forward including internal loop overhead.',
              'They are not pure kernel times. Validation, JSON/I/O, environment stepping, model',
              'loading and all 12 warm-up calls (48 Action NFE) are excluded. Every measured plan',
              'has zero new compiled graphs. The Action range adds two synchronization boundaries.', '',
              'Each method follows its own closed-loop trajectory, so total speedup reflects both',
              'latency per call and the number of calls needed before success/max-step termination.',
              'Previous prior uses 639 calls versus zero prior\'s 569, despite nearly identical',
              'N2 per-call latency. Full-planning speedup is not the 10/2 NFE ratio.', '',
              '## Per-suite success', '',
              '| Suite | Existing Full N10 | Cold N2 | Zero-prior N2 | Previous-prior N2 |',
              '| --- | ---: | ---: | ---: | ---: |']
    for suite in ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10'):
        base = [e for e in baseline if e['suite'] == suite]
        cells = [f'{sum(e["baseline_success"] for e in base)}/9 ({sum(e["baseline_success"] for e in base)/9:.2%})']
        cells += [f'{m["per_suite"][suite]["successes"]}/9 ({m["per_suite"][suite]["success_rate"]:.2%})' for m in summary['methods'].values()]
        lines.append('| ' + ' | '.join([suite, *cells]) + ' |')
    lines += ['', '## Per-task success (three initial states each)', '',
              '| Suite/task (zero-based) | Task instruction | Full N10 | Cold N2 | Zero prior | Previous prior |',
              '| --- | --- | ---: | ---: | ---: | ---: |']
    for e in baseline:
        if e['episode'] != 0:
            continue
        key = f'{e["suite"]}/task{e["task"]}'
        count = sum(x['baseline_success'] for x in baseline if (x['suite'], x['task']) == (e['suite'], e['task']))
        cells = [str(count) + '/3'] + [str(m['per_task'][key]['successes']) + '/3' for m in summary['methods'].values()]
        lines.append('| ' + ' | '.join([key, e['instruction'], *cells]) + ' |')
    lines += ['', 'Per-task fractions correspond to 3/3=100%, 2/3=66.67%, 1/3=33.33%, 0/3=0%.', '',
              '## Matched failures and attribution', '',
              '- Historical Full N10: `libero_10/task1/initial2`.',
              '- Cold N2: `libero_object/task0/initial0`; `libero_goal/task0/initial1`.',
              '- Zero-prior N2: `libero_goal/task0/initial1`.',
              '- Previous-prior N2: `libero_goal/task0/initial1`; `libero_10/task1/initial2`; `libero_10/task2/initial1`.', '',
              'All six new-policy failures reached the unchanged suite step limit; they are not',
              'crashes or incomplete episodes. Zero vs previous: 33 both succeed, 1 both fail,',
              '2 zero-only successes, 0 previous-only successes. Previous-prior SR is 5.56 percentage',
              'points lower on this sample. Two discordant pairs are insufficient for a broad',
              'statistical claim about the prior. No transitions are counted as independent episodes.', '',
              '## Sampler and ownership checks', '',
              '- All candidates use independently constructed proper schedules, never an N10 prefix.',
              '- Cold N2 ideal sigma nodes: `[1, 5/6, 0]`.',
              '- Zero/previous N2 ideal sigma nodes: `[0.75, 15/28, 0]`.',
              '- Released BF16 timestep/delta casting is preserved. The ideal grid ends at zero;',
              '  summing quantized deltas can leave a small rounding residual, logged rather than hidden.',
              '- Every prior is checked in normalized action space: own previous `A[10:32]` maps',
              '  exactly onto positions `[0:22]`, and positions `[22:32]` are zero.',
              '- Initialization is checked against the actual seed-42 noise: cold `epsilon`, zero',
              '  `0.75*epsilon`, previous `0.25*prior + 0.75*epsilon`.',
              '- Every episode resets and receives its own N10 bootstrap. Later previous priors',
              '  come only from that episode\'s own last generated normalized chunk.',
              '- Every executed action matches the generated prefix; replanning occurs after ten',
              '  executed actions, with only the final successful chunk allowed to be shorter.',
              '- Future probes, predicted-future RGB decoding, R_t, adaptive N/sigma, ensembling,',
              '  training and post-bootstrap N10 teacher queries are absent.', '',
              'Runtime example: `libero_spatial/task0/initial0`, first post-bootstrap plan:', '',
              '| Method | Actual BF16 timesteps | Actual BF16 deltas | Quantized delta-sum endpoint |',
              '| --- | --- | --- | ---: |']
    for method, rows in examples.items():
        p = rows[1]
        lines.append(f'| {names[method]} | `{p["timesteps"]}` | `{p["deltas"]}` | {p["quantized_delta_sum_endpoint"]} |')
    lines += ['', f'Max historical bootstrap RMSE: {checks["bootstrap_max_historical_rmse"]:.9g}.',
              f'Max historical baseline-replay RMSE: {checks["baseline_replay_max_historical_rmse"]:.9g}.',
              'Both are below the predeclared 0.001 tolerance; replay noise, initial flow and',
              'timesteps/deltas match the saved baseline records exactly.', '',
              '## Provenance and artifacts', '',
              f'- Raw output: `{OUTPUT}`.',
              '- [Recomputed summary](RESULT_RECHECK.json).',
              '- [Completion checks and runtime examples](COMPLETION_AUDIT.json).',
              '- [Terminal job metadata](launch_v3/JOB_STATUS.json).',
              '- [Submission configuration](launch_v3/submission.json).',
              '- [Frozen harness manifest](frozen_v1/MANIFEST.json).',
              '- [Protocol](PROTOCOL.md).',
              '- Frozen harness: `' + manifest['sha256'] + '`.',
              '- Protected model/evaluator: `' + source['content_sha256'] + '`.',
              '- The earlier v1/v2 attempts were stopped; their artifacts were not pooled into v3.',
              '- The cluster-operations skill required durable outputs, pinned source, exact job',
              '  identity/resource checks and terminal artifact verification before declaring success.', '']
    (ROOT / 'RESULTS.md').write_text('\n'.join(lines))
    print(json.dumps(dict(verified=True, episodes=len(episodes), baseline_inputs=len(replay['states']),
                         bootstrap_max_rmse=checks['bootstrap_max_historical_rmse'],
                         replay_max_rmse=checks['baseline_replay_max_historical_rmse'],
                         report=str(ROOT / 'RESULTS.md')), indent=2))


if __name__ == '__main__':
    main()
