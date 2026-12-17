"""Read-only CPU recheck of frozen E16 artifacts; never changes worker outputs."""
import argparse
from collections import Counter
import csv
import datetime
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

SOURCE = Path('/data/code/FastWAM/audit_runs/future_prior_e16_pilot_20260919_v1/source')
sys.path[:0] = [str(SOURCE), str(SOURCE / 'src')]
from experiments.libero.verify_future_prior_gate import verify, sha256
from experiments.libero.run_future_prior_pipeline import phase_spec, verify_pilot, verify_pipeline_outputs
from experiments.libero.build_future_prior_residuals import read_verified_plan, CAMERAS
from experiments.libero.analyze_future_prior import (
    METRICS, load_verified_residuals, analyze_arrays, mismatched_controls,
)


def equal_tree(actual, expected, path='root'):
    if isinstance(expected, dict):
        for key, value in expected.items():
            assert key in actual, (path, key)
            equal_tree(actual[key], value, path + '.' + key)
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path
        for index, value in enumerate(expected):
            equal_tree(actual[index], value, f'{path}[{index}]')
    elif isinstance(expected, (float, np.floating)):
        assert np.isclose(actual, expected, atol=1e-10, rtol=1e-10), (path, actual, expected)
    else:
        assert actual == expected, (path, actual, expected)


def distances(pred, gt):
    p, z = np.asarray(pred, dtype=np.float64).ravel(), np.asarray(gt, dtype=np.float64).ravel()
    squared = np.sum((p - z) ** 2)
    return np.array([np.sqrt(squared / len(z)),
                     1 - np.sum(p * z) / max(np.sqrt(np.sum(p*p) * np.sum(z*z)), 1e-8),
                     np.sqrt(squared) / (np.sqrt(np.sum(z*z)) + 1e-8)])


def independent_metrics(signal, errors):
    reliable = errors < 0.1
    scores = -signal
    pos, neg = scores[reliable], scores[~reliable]
    auc = ap = None
    if len(pos) and len(neg):
        auc = float(np.mean((pos[:, None] > neg) + 0.5 * (pos[:, None] == neg)))
        ap = 0.0
        for threshold in np.unique(scores):
            increment = np.sum((scores == threshold) & reliable) / len(pos)
            selected = scores >= threshold
            ap += increment * np.mean(reliable[selected])
    rho = None
    if len(signal) >= 3 and np.unique(signal).size > 1 and np.unique(errors).size > 1:
        rho = float(np.corrcoef(rankdata(signal), rankdata(errors))[0, 1])
    return {'spearman': rho, 'auroc_reliable': auc, 'auprc_average_precision_reliable': ap}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['pilot', 'full'], default='full')
    args = parser.parse_args()
    root = Path(f'/data/ckpt/FastWAM/audits/20260919_future_prior_e16_{args.phase}_v1')
    smoke = Path('/data/ckpt/FastWAM/audits/20260919_future_probe_validation_v2')
    implementation = verify(smoke, SOURCE)
    assert implementation['collection_source_sha256'] == 'b037b438d6798b88fd7c9020a36e250981d13ba447c8c7f415dae46b512a0bf7'
    if args.phase == 'full':
        verify_pilot(Path('/data/ckpt/FastWAM/audits/20260919_future_prior_e16_pilot_v1'),
                     implementation['collection_source_sha256'], implementation['smoke_result_sha256'])
    _, requested_tasks, trials = phase_spec(SOURCE, args.phase)
    marker_path = root / ('FULL_PIPELINE_COMPLETE.json' if args.phase == 'full' else 'PILOT_COMPLETE.json')
    marker = json.loads(marker_path.read_text())
    checked = verify_pipeline_outputs(root, requested_tasks, trials)
    equal_tree(marker, checked)
    assert marker['phase'] == args.phase
    for field in ('collection_source_sha256', 'smoke_result_sha256'):
        assert marker[field] == implementation[field]
    runtime = json.loads((root / 'runtime.json').read_text())
    assert [stage['returncode'] for stage in runtime['stages']] == [0, 0, 0]
    print('PASS immutable source, prerequisites, marker/artifact hashes, three stages', flush=True)

    manifest, rows, seeds, errors, full, drift, tasks, predictions, realized = load_verified_residuals(root / 'residuals')
    for path, digest in manifest['sources'].items():
        assert sha256(Path(path)) == digest, path
    positions = {tuple(t[k] for k in ('suite', 'task', 'episode', 'transition_idx')): i
                 for i, t in enumerate(manifest['transition_files'])}
    assert len(positions) == len(errors)
    assert predictions.shape == (len(errors), 4, 1, 48, 1, 14, 28)
    assert realized.shape == (len(errors), 1, 48, 1, 14, 28)
    for i in range(len(errors)):
        for seed in range(4):
            np.testing.assert_allclose(distances(predictions[i, seed], realized[i]), seeds[i, seed], rtol=1e-12, atol=1e-12)
    print(f'PASS {len(errors)} latent artifacts, {len(rows)*4} seed rows, independent distance formulas', flush=True)

    coverage, episodes, verified_transitions = set(), [], set()
    max_label_difference = 0.0
    for path in sorted((root / 'collection/future_prior_e16').glob('*/task*/episode*/episode.json')):
        episode = json.loads(path.read_text())
        identity = tuple(episode[k] for k in ('suite', 'task', 'episode'))
        assert identity not in coverage
        coverage.add(identity)
        assert episode['complete'] and episode['schema'] == 'future-prior-e16-v1'
        assert [episode[k] for k in ('H', 'E', 'K', 'full_overlap', 'action_nfe')] == [32, 16, 4, 16, 10]
        assert episode['probe_seeds'] == [0, 1, 2, 3] and episode['frame_offsets'] == [0, 4, 8, 12, 16]
        assert episode['seed'] == 42 and episode['instruction'] and episode['initial_state']
        assert episode['transitions'] == len(episode['plans']) - 1
        previous = previous_plan = None
        action_count = 0
        for index, plan in enumerate(episode['plans']):
            assert plan['index'] == index and plan['action_nfe'] == 10 and plan['start_sigma'] == 1.0
            assert plan['has_next_replan'] == (index < len(episode['plans']) - 1)
            current = read_verified_plan(path.parent, plan)
            action_count += plan['num_actions_executed']
            if previous is not None:
                i = positions[(*identity, index)]
                verified_transitions.add(i)
                assert previous_plan['num_actions_executed'] == 16 and plan['env_step'] - previous_plan['env_step'] == 16
                for camera in CAMERAS:
                    assert np.array_equal(previous[f'frames_{camera}'][-1], current[f'frames_{camera}'][0])
                for seed in range(4):
                    assert np.array_equal(predictions[i, seed], previous[f'prediction_seed{seed}'])
                delta = previous['normalized_action'][16:].astype(np.float64) - current['normalized_action'][:16].astype(np.float64)
                k4_check, full_check = np.sqrt(np.mean(delta[:4] ** 2)), np.sqrt(np.mean(delta ** 2))
                max_label_difference = max(max_label_difference, abs(k4_check-errors[i]), abs(full_check-full[i]))
                np.testing.assert_allclose([k4_check, full_check], [errors[i], full[i]], atol=1e-7, rtol=1e-6)
                assert int(k4_check < 0.1) == int(rows[i][0]['reliable_lt_0p1'])
                np.testing.assert_allclose(distances(previous['observation_latent'], current['observation_latent']), drift[i], atol=1e-12, rtol=1e-12)
            previous, previous_plan = current, plan
        episodes.append({k: episode[k] for k in ('suite', 'task', 'episode', 'instruction', 'success', 'termination_reason', 'transitions')} |
                        {'plans': len(episode['plans']), 'executed_actions': action_count,
                         'terminal_chunk_executed': previous_plan['num_actions_executed']})
        print(f'PASS episode {identity}: {len(episode["plans"])} plans, {episode["transitions"]} transitions', flush=True)
    assert coverage == {(suite, task, ep) for suite, task in requested_tasks for ep in range(trials)}
    assert verified_transitions == set(range(len(errors)))
    assert sum(e['plans'] for e in episodes) == manifest['plans']
    assert manifest['collected_video_probe_nfe'] == 4 * manifest['plans']
    assert manifest['vae_clip_encodes'] == len(errors) and manifest['extra_video_dit_calls_in_postprocessing'] == 0

    mean = seeds.mean(axis=1)
    summary = json.loads((root / 'analysis/summary.json').read_text())
    with (root / 'analysis/transitions_mean4.csv').open(newline='') as stream:
        mean_rows = list(csv.DictReader(stream))
    assert len(mean_rows) == len(errors)
    for i, row in enumerate(mean_rows):
        for field in row.keys() - set(METRICS):
            assert row[field] == rows[i][0][field], (i, field)
        np.testing.assert_array_equal([float(row[key]) for key in METRICS], mean[i])
    independent = {}
    for column, name in enumerate(METRICS):
        for signal_name, signal, reference in ((name, mean[:, column], summary['metrics'][name]),
                (name.replace('R_', 'drift_'), drift[:, column], summary['drift'][name.replace('R_', 'drift_')])):
            independent[signal_name] = independent_metrics(signal, errors)
            equal_tree(reference, independent[signal_name])
    recomputed = analyze_arrays(mean, seeds, errors, full, drift, tasks)
    equal_tree(summary, recomputed)
    print('PASS mean4 CSV, independent rho/AUC/AP, full task/MI/seed/drift statistics', flush=True)
    mismatch = mismatched_controls(predictions, realized, errors, tasks)
    equal_tree(summary['mismatched_future'], mismatch)
    mismatch_summary = {}
    for scope, control in mismatch.items():
        mismatch_summary[scope] = {}
        for name in METRICS:
            correlations = [run[name]['spearman'] for run in control['runs']]
            mismatch_summary[scope][name] = {'rho_mean': float(np.mean(correlations)),
                'rho_q05': float(np.quantile(correlations, .05)), 'rho_q95': float(np.quantile(correlations, .95)),
                'auroc_mean': float(np.mean([run[name]['auroc_reliable'] for run in control['runs']]))}
    result = {'phase': args.phase, 'rechecked_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'recheck_passed': True, 'source_sha256': implementation['collection_source_sha256'],
        'complete_marker_sha256': sha256(marker_path), 'artifacts': checked['artifacts'],
        'episodes': episodes, 'transitions': len(errors), 'plans': manifest['plans'], 'seed_rows': 4*len(errors),
        'reliable_count': int(np.sum(errors < .1)), 'stale_count': int(np.sum(errors >= .1)),
        'k4_mean': float(np.mean(errors)), 'k4_median': float(np.median(errors)),
        'full16_mean': float(np.mean(full)), 'float64_label_max_difference': float(max_label_difference),
        'normal_action_nfe': 10*manifest['plans'], 'probe_video_nfe': 4*manifest['plans'], 'probe_action_nfe': 0,
        'independent_metrics': independent, 'mismatched_future': mismatch_summary,
        'all_statistics_and_controls_recomputed': True, 'gpu_models_rerun': False,
        'scientific_conclusion_reviewed': False}
    print('RECHECK_RESULT_JSON=' + json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
