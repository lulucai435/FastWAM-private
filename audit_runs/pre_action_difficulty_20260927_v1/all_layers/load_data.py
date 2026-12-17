"""Validate identities and provenance before layer-wise CPU analysis."""
from pathlib import Path
import numpy as np
from io_utils import read, sha, validate_plan
from feature_defs import PRIMARY, CONTROLS

HERE = Path(__file__).resolve().parent
RAW = Path('/data/ckpt/FastWAM/audits/20260927_preaction_layers_v1')


def load_data():
    plan = validate_plan(HERE / 'frozen_v1/RUN_PLAN.json')
    complete = read(RAW / 'FEATURES_COMPLETE.json')
    assert complete['plan_sha256'] == sha(HERE / 'frozen_v1/RUN_PLAN.json')
    assert complete['features_sha256'] == sha(RAW / 'FEATURES.npz')
    assert complete['runtime_sha256'] == sha(RAW / 'runtime.json')
    assert complete['counts'] == dict(warmup_prefills=3, measured_prefills=772,
        action_nfe=0, forbidden_action_attempts=0, environment_steps=0)
    runtime = read(RAW / 'runtime.json')
    assert runtime['action_guards_installed'] and runtime['first_frame_causal']
    assert runtime['compiled_video_prefill'] and runtime['future_noise_seed'] == 71
    assert runtime['plan_sha256'] == complete['plan_sha256']
    cat = read(HERE / 'frozen_v1/INPUTS.json')
    assert len(complete['states']) == len(cat['entries']) == plan['states'] == 772
    for row, entry in zip(complete['states'], cat['entries']):
        assert row['id'] == entry['id'] and row['key'] == entry['key']
        assert row['source_plan_sha256'] == entry['current']['sha256']
        assert row['observed_action_nfe'] == 0 and row['rng_unchanged']
    with np.load(RAW / 'FEATURES.npz', allow_pickle=False) as f:
        data = {name: f[name].copy() for name in f.files}
    assert data['X'].shape == (772, 180) and np.isfinite(data['X']).all()
    assert data['names'].tolist() == [f'l{layer:02d}/V/{name}' for layer in range(30) for name in PRIMARY]
    with np.load(HERE / 'frozen_v1/STAGE1_FEATURES.npz', allow_pickle=False) as old:
        for name in ('s','y','tasks','keys','s_bins','s_bin_edges'):
            np.testing.assert_array_equal(data[name], old[name])
        np.testing.assert_allclose(data['X'][:, 114:120], old['X'][:, :6], rtol=1e-12, atol=1e-12)
        data['X'] = np.column_stack([data['X'], old['X'][:, 6:8]])
        data['names'] = np.concatenate([data['names'], np.array(CONTROLS)])
    assert len(set(data['tasks'])) == 28
    assert data['keys'].tolist() == [str(e['key']) for e in cat['entries']]
    return data
