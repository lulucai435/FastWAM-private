"""Read archived current Video-DiT V; no model/environment imports or inference."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from feature_defs import PRIMARY, CONTROLS, current_features, old_tail_controls

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / 'prior_guided_compute_20260927_v1'
HELDOUT = ROOT.parent / 'heldout_task_generalization_20260926_v1'
RAW = Path('/data/ckpt/FastWAM/audits/20260926_heldout_task_generalization_replay_v2')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    if (ROOT / 'FEATURES.npz').exists() or (ROOT / 'INVENTORY.json').exists():
        raise FileExistsError('Preserve extracted features; use a new audit version for changes')
    torch.set_num_threads(2)
    prior_review = read(PRIOR / 'REVIEW_COMPLETE.json')
    assert prior_review['goal_requirements_complete'] and prior_review['states'] == 772
    for name, digest in prior_review['artifacts'].items():
        assert sha(PRIOR / name) == digest, name
    numerical = PRIOR / 'verified_analysis_v1/NUMERICAL_REVIEW.json'
    assert sha(numerical) == prior_review['numerical_review_sha256']
    label_path = PRIOR / 'verified_analysis_v1/SUMMARY.json'
    assert sha(label_path) == read(numerical)['artifacts']['SUMMARY.json']
    summary = read(label_path)
    primary, = [r for r in summary['thresholds'] if r['delta'] == .01]
    catalog_path = PRIOR / 'frozen_v1/INPUTS.json'
    assert sha(catalog_path) == read(PRIOR / 'frozen_v1/RUN_PLAN.json')['inputs_sha256']
    catalog = read(catalog_path)
    feature_manifest_path = RAW / 'features/FEATURES_COMPLETE.json'
    heldout_review = read(HELDOUT / 'REVIEW_COMPLETE.json')
    assert sha(feature_manifest_path) == heldout_review['features_complete_sha256']
    feature_manifest = read(feature_manifest_path)
    by_key = {tuple(r['key']): r for r in feature_manifest['states']}
    assert len(by_key) == 856
    features, inventory = [], []
    started = time.monotonic()
    feature_seconds = 0.
    for entry in catalog['entries']:
        archived = by_key[tuple(entry['key'])]
        assert archived['source_sha256'] == entry['current']['sha256']
        assert archived['id'] == entry['current']['id']
        path = RAW / 'features' / archived['file']
        assert sha(path) == archived['sha256']
        bundle = torch.load(path, map_location='cpu', weights_only=True)
        assert bundle['key'] == entry['key'] and bundle['layer'] == 19 and bundle['feature'] == 'V'
        assert bundle['current_seed'] == 71
        current = bundle['current']
        assert current.shape == (98, 3072) and current.dtype == torch.bfloat16
        assert torch.isfinite(current).all()
        assert all(r['current_l19_V_equal_seed71'] for r in archived['calls'])
        h = current.float().numpy()
        start = time.monotonic()
        values, flags = current_features(h)
        controls = old_tail_controls(entry['prior_normalized_16x7'])
        feature_seconds += time.monotonic()-start
        features.append(np.concatenate([values, controls]))
        inventory.append(dict(id=entry['id'], key=entry['key'], current_state_id=archived['id'],
            file=str(path), sha256=archived['sha256'], source_plan_sha256=archived['source_sha256'],
            archived_layer=19, archived_representation='V', shape=[98, 3072],
            current_seed=71, **flags))
        if entry['id'] % 100 == 0:
            print('PRE_ACTION_ARCHIVED_FEATURES', entry['id'], flush=True)
    matrix = np.stack(features)
    assert matrix.shape == (772, 8) and np.isfinite(matrix).all()
    np.savez_compressed(ROOT / 'FEATURES.npz', X=matrix, names=np.array(PRIMARY+CONTROLS),
        s=np.array([e['signal'] for e in catalog['entries']]), y=np.array(primary['nstar'], dtype=np.int64),
        tasks=np.array([f"{e['key'][0]}/task{e['key'][1]}" for e in catalog['entries']]),
        keys=np.array([str(e['key']) for e in catalog['entries']]),
        s_bins=np.array([e['signal_bin'] for e in catalog['entries']], dtype=np.int64),
        s_bin_edges=np.array(catalog['signal_bin_edges']))
    metadata = dict(schema='pre-action-archived-v1', states=772, tasks=28, episodes=84,
        primary_candidates=list(PRIMARY), controls=list(CONTROLS), entries=inventory,
        available_layers=[19], available_representations=['V'],
        coverage='Only the archived current l19/V tensors; not an all-layer search',
        added_action_nfe=0, added_video_prefills=0, environment_steps=0,
        cuda_used=False, elapsed_seconds=time.monotonic()-started,
        cpu_feature_seconds=feature_seconds, feature_matrix_sha256=sha(ROOT / 'FEATURES.npz'),
        input_catalog_sha256=sha(catalog_path), oracle_summary_sha256=sha(label_path),
        prior_review_sha256=sha(PRIOR / 'REVIEW_COMPLETE.json'),
        archived_feature_manifest_sha256=sha(feature_manifest_path),
        protocol_sha256=sha(ROOT / 'PROTOCOL.md'), definitions_sha256=sha(ROOT / 'feature_defs.py'))
    (ROOT / 'INVENTORY.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')
    print('PRE_ACTION_EXTRACTION_COMPLETE', matrix.shape, 'seconds', metadata['elapsed_seconds'], flush=True)


if __name__ == '__main__':
    main()
