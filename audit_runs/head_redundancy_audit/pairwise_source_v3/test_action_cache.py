"""Tiny cache validation checks; no model or experiment data."""
import tempfile
from pathlib import Path

import numpy as np

from action_cache import load_actions, save_actions


with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / 'actions.npz'
    baseline = np.zeros((32, 14), dtype=np.float32)
    edge = (5, 2, 'video')
    actions = {edge: np.ones_like(baseline)}
    metadata = {'frozen_input_sha256': 'synthetic-input'}
    save_actions(path, 0, baseline, actions, metadata)
    loaded = load_actions(path, 0, baseline, metadata, [edge])
    assert np.array_equal(loaded[edge], actions[edge])
    for state_id, base, meta, required in (
        (1, baseline, metadata, [edge]),
        (0, baseline + 1, metadata, [edge]),
        (0, baseline, {'frozen_input_sha256': 'changed'}, [edge]),
        (0, baseline, metadata, [(5, 3, 'video')]),
    ):
        try:
            load_actions(path, state_id, base, meta, required)
        except AssertionError:
            pass
        else:
            raise AssertionError('Invalid cache accepted')
print('PASS: action round-trip; wrong state, baseline, provenance and missing edge rejected')
