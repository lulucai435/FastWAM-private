"""Read-only full-artifact CPU recheck, then publish the reviewed local report.

Worker outputs and frozen snapshots are never modified. No model or environment
is instantiated. Verdict is the documented descriptive scientific review, not a
newly fitted decision rule or a score-sign optimization.
"""
import csv
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import shutil
import statistics
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

LOCAL = Path(__file__).resolve().parent
FROZEN = LOCAL / 'frozen_v2'
RAW = Path('/data/ckpt/FastWAM/audits/20260926_heldout_task_generalization_replay_v2')
sys.path.insert(0, str(FROZEN))
from common import read, save, sha, replay_config, FEATURE_SHA, SEEDS
from preflight import verify
from validate_replay import verify_collected
import analyze


def same(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b), (set(a), set(b))
        for k in a:
            same(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            same(x, y)
    elif isinstance(a, float):
        np.testing.assert_allclose(a, b, rtol=2e-10, atol=2e-12)
    else:
        assert a == b, (a, b)


def main():
    torch.set_num_threads(2)
    cohort = verify()
    pinned = verify_collected()
    job = read(LOCAL / 'JOB_COMPLETE_REPLAY_V2.json')
    assert job['name'] == 'pt-kmntjzlr' and job['state'] == 'SUCCEEDED' and job['lme']['current_retries'] == 0
    complete = read(RAW / 'PIPELINE_COMPLETE.json')
    expected = dict(episodes=84, tasks=28, states=856, transitions=772, environment_steps=0, training_steps=0)
    for k, v in expected.items():
        assert complete[k] == v
    for name, key in [('runtime.json', 'runtime_sha256'), ('INPUTS.json', 'inputs_sha256'),
        ('features/FEATURES_COMPLETE.json', 'features_manifest_sha256'), ('SUMMARY.json', 'summary_sha256')]:
        assert sha(RAW / name) == complete[key]
    assert complete['stages'] == read(RAW / 'runtime.json')['stages']
    assert [(r['stage'], r['state'], r['returncode']) for r in complete['stages']] == [
        ('features', 'SUCCEEDED', 0), ('analysis', 'SUCCEEDED', 0)]
    assert sha(RAW / 'INPUTS.json') == pinned['inputs_sha256'] == sha(FROZEN / 'REPLAY_INPUTS.json')
    marker = read(RAW / 'ANALYSIS_COMPLETE.json')
    assert (marker['fixed_candidates'], marker['tasks'], marker['episodes']) == (1, 28, 84)
    assert set(marker['artifacts']) == {'fixed_scores.npz', 'SUMMARY.json', 'per_task.csv', 'RESULTS_DRAFT.md'}
    for name, digest in marker['artifacts'].items():
        assert sha(RAW / name) == digest
    runtime = read(RAW / 'features/runtime.json')
    for k, v in dict(compiled=True, dtype='bfloat16', emulate_precision_casts=False,
        checkpoint_sha256='1000437cfcf55c000094f79a2600634c502bcb5b492476b94bf8509883a49579',
        stats_sha256='30f81ad7d5076e97323e3328bce003e01a04cb21327b5bacd21bb72846768638',
        production_source_sha256=FEATURE_SHA, fixed_layer=19, fixed_feature='V', seeds=list(SEEDS),
        inputs_sha256=sha(RAW / 'INPUTS.json'), harness_manifest_sha256=sha(FROZEN / 'MANIFEST.json'),
        environment_steps=0, training_steps=0).items():
        assert runtime[k] == v, k
    assert runtime['gpu'] == 'NVIDIA H100 80GB HBM3'
    cfg = OmegaConf.load(RAW / 'features/config.yaml')
    expected_cfg = replay_config(pinned['collection_config'], RAW / 'features')
    assert OmegaConf.to_container(cfg, resolve=True) == OmegaConf.to_container(expected_cfg, resolve=True)
    features = read(RAW / 'features/FEATURES_COMPLETE.json')
    assert features['counts'] == read(RAW / 'features/COUNTS.json') == dict(
        warmup_calls=3, measured_calls=3172, completed_action_nfe=31750)
    noise_hashes = {}
    for seed in SEEDS:
        noise = torch.randn((1, 48, 2, 14, 28), generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16).contiguous()
        noise_hashes[seed] = hashlib.sha256(str((str(noise.dtype), list(noise.shape))).encode() +
                                          noise.view(torch.uint8).numpy().tobytes()).hexdigest()
    call_count, graphs = 0, 0
    for row in features['states']:
        for call in row['calls']:
            call_count += 1
            assert call['noise_sha256'] == noise_hashes[call['seed']]
            graphs += call['compile_graphs_delta']
    assert call_count == 3172
    cat = read(RAW / 'INPUTS.json')
    # Reads every archive, verifies shapes/identities/hashes/causality, rechecks
    # original action labels, and recomputes every seed distance two ways.
    scores, differences = analyze.collect_scores(RAW, cat, features)
    with np.load(RAW / 'fixed_scores.npz', allow_pickle=False) as data:
        assert data['transition_keys'].tolist() == [str(t['key']) for t in cat['transitions']]
        np.testing.assert_allclose(data['scores'], scores, rtol=2e-10, atol=2e-12)
    summary = read(RAW / 'SUMMARY.json')
    assert summary['signal'] == cohort['signal']
    assert summary['within_seed_current_differences'] == differences
    # describe() checks scipy against the independent manual-rank/AUC/AP code
    # for the pooled population and every task, including raw-space demeaning.
    held = analyze.summarize(cat, scores, cohort)
    same(held, summary['heldout'])
    assert len(held['per_task']) == 28 and all(r['episodes'] == 3 for r in held['per_task'])
    dev = read(FROZEN / 'DEVELOPMENT_SUMMARY.json')['A']
    same(dev, summary['development']['pooled'])
    for name, rows in [('heldout', held['per_task']), ('development', list(dev['per_task'].values()))]:
        for label in ('k4', 'full16'):
            reported = summary[name]['task_' + label + '_distribution']
            same(analyze.distribution(rows, 'rho_' + label), reported)
            vals = [r['rho_' + label] for r in rows if r['rho_' + label] is not None]
            quartiles = statistics.quantiles(vals, n=4, method='inclusive')
            np.testing.assert_allclose(quartiles, [reported['q1'], reported['median'], reported['q3']],
                                       rtol=2e-10, atol=2e-12)
    with (RAW / 'per_task.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows == [{k: '' if v is None else str(v) for k, v in row.items()} for row in held['per_task']]
    draft = (RAW / 'RESULTS_DRAFT.md').read_text()
    assert draft == analyze.render(summary)
    print('HELDOUT_FULL_POSTRUN_RECHECK_PASS', flush=True)

    # Descriptive verdict follows the preregistered qualitative scope: retained
    # pooled/within-task association for both labels and broadly positive tasks.
    interpretation = (
        '**Task-general signal: PASS (descriptive, within these held-out suites).**\n\n'
        'The fixed signal generalizes in direction to most held-out tasks, but is not uniformly strong. '
        'K4 rho attenuates from0.601 to0.487 (task-demeaned:0.538 to0.434); full16 remains '
        '0.554 pooled and0.541 task-demeaned. K4 is positive in26/28 tasks (92.9%), with median0.380; '
        'full16 is positive in24/28 (85.7%). This supports cross-task association without feature reselection, '
        'not universal task-level reliability or a calibrated deployment threshold.\n\n'
        'K4 exceptions: libero_10/task5 (−0.276) and libero_spatial/task9 (−0.233). '
        'Full16 is also negative for libero_goal/task4 (−0.136) and task6 (−0.110), '
        'in addition to those two tasks. Several positive effects are near zero; '
        'a positive sign is not a claim of statistical significance. '
        'PASS is a qualitative audit verdict, not a formal hypothesis-test result.')
    report = draft.replace('Task-general signal: PENDING SCIENTIFIC REVIEW (not a verdict).', interpretation)
    report = report.replace(
        'This automatically generated draft requires post-run artifact review and a descriptive PASS/PARTIAL/FAIL verdict.',
        '## Execution and verification\n\n'
        'Job pt-kmntjzlr succeeded on September26, 2026 at22:38:35 +08:00, with zero retries; '
        'runtime62m50s on one NVIDIA H100 80GB HBM3 (torch2.7.1+cu128 / CUDA12.8). '
        '3172 measured joint calls plus3 warmups completed31750 Action-DiT evaluations. '
        'No environment or training steps were run in this replay. The original84-episode '
        'collection was preserved after a standalone-config failure in v1; only the unused '
        'training-log output path was corrected. Original action labels were never replaced.\n\n'
        'Post-run CPU review checked source/config/cohort and archive hashes, all84 initial-state '
        'identities, all772 original labels/pairings, all856 saved feature bundles, every seed '
        'distance, trace structure and noise identity, plus all pooled/per-task metrics against '
        'independent rank/AUC/AP formulas. Quartiles and CSV/Markdown tables were cross-checked. '
        f'Within-state current-V seed differences: {differences}; measured compile-graph additions: {graphs}. '
        'No collection-action or existing-state KV numerical replay gate was added.\n\n'
        'Artifacts: `SUMMARY.json`, `per_task.csv`, `fixed_scores.npz`, `REVIEW_COMPLETE.json`, '
        '`COMPLETION_AUDIT.md`. Reliable AP should be read against the87.56% reliable prevalence; '
        'the reliable/stale AUROC is0.862, and stale AP0.505 against12.44% prevalence.')
    assert 'PENDING SCIENTIFIC REVIEW' not in report
    assert sum(line.startswith('| libero_') for line in report.splitlines()) == 28
    (LOCAL / 'RESULTS.md').write_text(report)
    for name in ('SUMMARY.json', 'per_task.csv', 'fixed_scores.npz'):
        shutil.copyfile(RAW / name, LOCAL / name)
    save(LOCAL / 'REVIEW_COMPLETE.json', dict(scientific_review_complete=True,
        verdict='PASS', verdict_scope='Descriptive held-out association; not universal task-level reliability',
        verified_at=datetime.now(timezone.utc).isoformat(), job='pt-kmntjzlr', raw=str(RAW),
        tasks=28, episodes=84, states=856, transitions=772, measured_calls=3172, action_nfe=31750,
        original_labels_verified=772, feature_bundles_verified=856, seed_distances_verified=3088,
        independent_statistics=True, independent_quartiles=True, source_config_cohort_verified=True,
        original_failed_episodes_retained=3, within_seed_current_differences=differences,
        compile_graphs_added=graphs, fixed_candidates=1, no_reselection=True,
        harness_manifest_sha256=sha(FROZEN / 'MANIFEST.json'),
        pipeline_complete_sha256=sha(RAW / 'PIPELINE_COMPLETE.json'),
        features_complete_sha256=sha(RAW / 'features/FEATURES_COMPLETE.json'),
        reviewer_script_sha256=sha(__file__),
        artifacts={name: sha(LOCAL / name) for name in ('RESULTS.md', 'SUMMARY.json', 'per_task.csv', 'fixed_scores.npz')}))
    print('HELDOUT_REVIEWED_REPORT_PUBLISHED', LOCAL / 'RESULTS.md', flush=True)


if __name__ == '__main__':
    main()
