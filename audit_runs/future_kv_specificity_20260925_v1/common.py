"""Fixed inputs and transparent helpers; never imports model/environment code."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AUDITS = Path('/data/code/FastWAM/audit_runs')
PREVIOUS = AUDITS / 'future_kv_reliability_20260925_v1'
RAW = Path('/data/ckpt/FastWAM/audits/20260925_future_kv_reliability_v1')
INPUT_SHA = 'f03ba5091ab305f18ab080a4aaf7aec7d64d828839039708c0d8dcd41720ad96'
SCORES_SHA = 'f6983b0ecde5bb08b9e5bc47ed8600b2f78102e89ff7ae8daf3ff96e9fd3fff3'
NOISE_SEEDS = (71, 72, 73, 74)
ASSIGNMENT_SEEDS = tuple(range(1000, 1064))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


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


def catalog():
    p = PREVIOUS / 'frozen_v2/INPUTS.json'
    assert sha(p) == INPUT_SHA
    result = read(p)
    assert len(result['transitions']) == 372 and len(result['states']) == 408
    return result


def wrong_donors(tasks, episodes, seed):
    tasks, episodes = np.asarray(tasks), np.asarray(episodes)
    if len(tasks) != len(episodes):
        raise ValueError('Mismatched identities')
    rng = np.random.default_rng(seed)
    donors = []
    for task, ep in zip(tasks, episodes):
        eligible = np.flatnonzero((tasks == task) & (episodes != ep))
        if not len(eligible):
            raise ValueError('No same-task different-episode donor')
        donors.append(rng.choice(eligible))
    return np.asarray(donors, dtype=np.int64)


def pair_distances(source, target):
    """All donor-row/target-column relative distances; denominator is target."""
    a, b = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError('Invalid flattened KV shapes')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite KV')
    aa, bb = np.einsum('ij,ij->i', a, a), np.einsum('ij,ij->i', b, b)
    squared = aa[:, None] + bb[None, :] - 2 * (a @ b.T)
    if np.min(squared) < -1e-9 * max(1, float(aa.max()), float(bb.max())):
        raise ValueError('Invalid squared distance')
    return np.sqrt(np.maximum(squared, 0)) / np.maximum(np.sqrt(bb)[None, :], 1e-12)


def direct_distance(source, target):
    a, b = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))
