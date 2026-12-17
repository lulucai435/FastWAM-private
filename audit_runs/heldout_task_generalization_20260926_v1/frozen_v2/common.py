"""Frozen paths and pure helpers for the held-out audit; no model imports."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AUDITS = Path('/data/code/FastWAM/audit_runs')
COLLECTION_SOURCE = AUDITS / 'future_prior_e16_pilot_20260919_v1/source'
FEATURE_SOURCE = AUDITS / 'one_pass_future_kv_20260924_v1/source_v1'
REFERENCE = AUDITS / 'future_kv_reliability_20260925_v1/frozen_v2'
ASSETS = AUDITS / 'fixed_n_closed_loop_20260917_assets'
LIBERO = Path('/data/code/FastWAM/third_party/LIBERO/libero/libero')
SUITES = ('libero_10', 'libero_goal', 'libero_object', 'libero_spatial')
SEEDS = (71, 72, 73, 74)
COLLECTION_SHA = 'b037b438d6798b88fd7c9020a36e250981d13ba447c8c7f415dae46b512a0bf7'
FEATURE_SHA = 'ca66b3052f13c28c27f9636d00da2dbaa84dae3ed9500df9cdf32be48b52eed3'
DEVELOPMENT_INPUT_SHA = 'f03ba5091ab305f18ab080a4aaf7aec7d64d828839039708c0d8dcd41720ad96'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def relative_l2(source, target):
    a, b = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    assert a.shape == b.shape == (98, 3072)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def source_manifest(root, expected):
    value = read(root / 'SOURCE_MANIFEST.json')
    assert hashlib.sha256(json.dumps(value['files'], sort_keys=True).encode()).hexdigest() == expected
    for item in value['files']:
        assert sha(root / item['path']) == item['sha256'], item['path']
    return value


def replay_config(collection_config, output):
    """Resolve a saved Hydra config outside Hydra without a wall-clock resolver.

    Top-level output_dir is a training-log destination containing ${now:...};
    pinning it to this replay's output removes that irrelevant interpolation.
    Model, data preprocessing and all inference settings remain unchanged.
    """
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(collection_config)
    cfg.output_dir = str(output)
    cfg.EVALUATION.output_dir = str(output)
    cfg.FUTURE_PRIOR.enabled = False
    OmegaConf.resolve(cfg)
    return cfg
