"""Small action-tensor caches with explicit input and inference-source provenance."""
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def provenance(input_path, model_source):
    source = Path(__file__).parent
    return {'frozen_input_sha256': digest(input_path),
            'model_source_manifest_sha256': digest(Path(model_source) / 'SOURCE_MANIFEST.json'),
            'runner_sha256': digest(source / 'run_pairwise.py'),
            'edge_hooks_sha256': digest(source / 'edge_hooks.py')}


def save_actions(path, state_id, baseline, actions, metadata):
    edges = sorted(actions)
    assert baseline.shape == (32, 14) and baseline.dtype == np.float32
    values = np.stack([actions[edge] for edge in edges])
    assert values.shape == (len(edges), 32, 14) and values.dtype == np.float32
    assert np.isfinite(baseline).all() and np.isfinite(values).all()
    with Path(path).open('xb') as stream:
        np.savez_compressed(stream, state_id=state_id, baseline=baseline, actions=values,
                            edges_json=json.dumps(edges), metadata_json=json.dumps(metadata, sort_keys=True))


def load_actions(path, state_id, baseline, expected_metadata, required_edges):
    with np.load(path, allow_pickle=False) as archive:
        assert int(archive['state_id']) == state_id
        assert np.array_equal(archive['baseline'], baseline), 'Cached baseline is not bitwise identical'
        assert json.loads(str(archive['metadata_json'].item())) == expected_metadata, 'Cache provenance mismatch'
        edges = [tuple(edge) for edge in json.loads(str(archive['edges_json'].item()))]
        assert edges == sorted(set(edges))
        values = archive['actions']
        assert values.shape == (len(edges), 32, 14) and values.dtype == np.float32
        assert np.isfinite(values).all()
    cache = dict(zip(edges, values))
    assert set(required_edges) <= set(cache), 'Cache is missing requested edges'
    return {edge: cache[edge] for edge in required_edges}
