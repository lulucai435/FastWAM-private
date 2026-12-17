"""Pin the existing held-out state pairs and selected scores; no model/env calls."""
import hashlib
import json
from pathlib import Path

import numpy as np

from definitions import signal_bins

HERE = Path(__file__).resolve().parent
AUDITS = HERE.parent
HELDOUT = AUDITS / 'heldout_task_generalization_20260926_v1'
RAW = Path('/data/ckpt/FastWAM/audits/20260926_heldout_task_generalization_replay_v2')
SOURCE = AUDITS / 'one_pass_future_kv_20260924_v1/source_v1'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def main():
    review = read(HELDOUT / 'REVIEW_COMPLETE.json')
    assert review['scientific_review_complete'] and review['transitions'] == 772
    for name, digest in review['artifacts'].items():
        assert sha(HELDOUT / name) == digest
    cat = read(RAW / 'INPUTS.json')
    assert sha(RAW / 'INPUTS.json') == read(HELDOUT / 'frozen_v2/REPLAY_PROVENANCE.json')['inputs_sha256']
    assert len(cat['transitions']) == 772 and len(cat['episodes']) == 84
    with np.load(HELDOUT / 'fixed_scores.npz', allow_pickle=False) as data:
        scores = data['scores'].copy()
        assert data['transition_keys'].tolist() == [str(t['key']) for t in cat['transitions']]
    assert scores.shape == (772, 4) and np.isfinite(scores).all()
    values = scores.mean(axis=1)
    edges, bins = signal_bins(values)
    source_manifest = read(SOURCE / 'SOURCE_MANIFEST.json')
    expected = 'ca66b3052f13c28c27f9636d00da2dbaa84dae3ed9500df9cdf32be48b52eed3'
    assert hashlib.sha256(json.dumps(source_manifest['files'], sort_keys=True).encode()).hexdigest() == expected
    for row in source_manifest['files']:
        assert sha(SOURCE / row['path']) == row['sha256']
    import torch
    noise = torch.randn((1, 32, 7), generator=torch.Generator(device='cpu').manual_seed(42), dtype=torch.float32)[0].numpy()
    entries, unique_files = [], {}
    for index, transition in enumerate(cat['transitions']):
        previous, current = [cat['states'][transition[k]] for k in ('previous_state', 'current_state')]
        assert previous['key'][:3] == current['key'][:3] and current['key'] == transition['key']
        assert current['key'][3] == previous['key'][3] + 1 and current['env_step'] - previous['env_step'] == 16
        for state in (previous, current):
            if state['file'] not in unique_files:
                assert sha(state['file']) == state['sha256']
                unique_files[state['file']] = state['sha256']
        with np.load(previous['file'], allow_pickle=False) as old, np.load(current['file'], allow_pickle=False) as new:
            prior = old['normalized_action'][16:32].copy()
            assert prior.shape == (16, 7) and prior.dtype == np.float32 and np.isfinite(prior).all()
            assert new['normalized_proprio'].shape == (1, 8)
            np.testing.assert_array_equal(new['initial_noise'], noise)
            for camera in ('image', 'wrist_image'):
                np.testing.assert_array_equal(old['frames_' + camera][-1], new['frames_' + camera][0])
        entries.append(dict(id=index, key=current['key'], previous=previous, current=current,
            signal=float(values[index]), seed_distances=scores[index].tolist(), signal_bin=int(bins[index]),
            prior_normalized_16x7=prior.tolist(), original_k4_rmse=transition['k4_rmse'],
            original_full16_rmse=transition['full16_rmse'], episode_success=transition['episode_success']))
        if index % 100 == 0:
            print('PRIOR_SWEEP_INPUT_VERIFIED', index, flush=True)
    task_names = sorted({(e['key'][0], e['key'][1]) for e in entries})
    assert len(task_names) == 28 and {e['key'][1] for e in entries} == set(range(3, 10))
    save(HERE / 'INPUTS.json', dict(schema='prior-guided-compute-inputs-v1', entries=entries,
        tasks=28, episodes=84, states=772, original_plans=856, original_inputs=str(RAW / 'INPUTS.json'),
        original_inputs_sha256=sha(RAW / 'INPUTS.json'), signal_artifact=str(HELDOUT / 'fixed_scores.npz'),
        signal_artifact_sha256=sha(HELDOUT / 'fixed_scores.npz'),
        signal_review_sha256=sha(HELDOUT / 'REVIEW_COMPLETE.json'),
        source=str(SOURCE), source_sha256=expected, signal=dict(layer=19, feature='V', metric='relative_l2',
        seeds=[71,72,73,74], aggregation='mean_of_scalar_distances', sign='positive_compute'),
        signal_bin_edges=edges.tolist(), signal_bin_counts=np.bincount(bins, minlength=5).tolist(),
        action_noise_seed=42, original_files=unique_files, environment_steps=0, training_steps=0,
        schedule_choice='awaiting_user_clarification'))
    save(HERE / 'ANALYSIS_PLAN.json', dict(primary_delta=.01, secondary_deltas=[.005,.02,.04],
        error='float32 RMSE over current first16 actions, all7 dimensions, fresh N10 target',
        oracle='minimum N whose complete suffix satisfies strict e < delta',
        Ns=list(range(1,11)), signal_bin_edges=edges.tolist(), signal_bin_counts=np.bincount(bins,minlength=5).tolist(),
        bin_policy='pooled signal-only quintiles; right boundary assignment; no splitting ties',
        task_bin_min_states_for_comparison=3, nonmonotonic_tolerances=[0.,1e-6],
        theoretical_reduction='1 - mean(Nstar)/10; Action-DiT only; not measured wall-clock speedup',
        expected_sweep_nfe=42460, expected_nfe_per_state=55,
        classifier=False, adaptive_closed_loop=False))
    print('PRIOR_SWEEP_INPUTS_READY: 28 tasks / 84 episodes / 772 prior-bearing states', flush=True)


if __name__ == '__main__':
    main()
