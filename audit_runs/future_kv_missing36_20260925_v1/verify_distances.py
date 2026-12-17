"""Independent CPU recomputation of the 36 new B distances, not replay equality."""
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'frozen_v1'))
from common import RAW, catalog, read, save, sha


def main():
    torch.set_num_threads(2)
    root = Path(read(HERE / 'SUBMISSION_PLAN.json')['output'])
    with np.load(HERE / 'complete_B.npz', allow_pickle=False) as data:
        b, mask = data['B'].copy(), data['supplemented'].copy()
    errors = []
    for i, transition in enumerate(catalog()['transitions']):
        if not mask[i]:
            continue
        values = []
        for base, sid in [(root, transition['previous_state']), (RAW, transition['current_state'])]:
            row = read(base / f'state{sid:04d}.json')
            entry = row['current']
            path = base / 'kv' / entry['file']
            assert sha(path) == entry['sha256']
            bundle = torch.load(path, map_location='cpu', weights_only=True)
            assert bundle['identity'] == row['key'] and bundle['kind'] == 'current' and bundle['seed'] == 71
            values.append(bundle['kv'][19, 1].float().numpy().astype(np.float64).ravel())
        x, y = values
        delta = x - y
        recomputed = math.sqrt(float(delta @ delta)) / max(math.sqrt(float(y @ y)), 1e-12)
        assert math.isclose(recomputed, b[i], rel_tol=2e-12, abs_tol=2e-14)
        errors.append(abs(recomputed - float(b[i])))
    assert len(errors) == 36
    review = read(HERE / 'REVIEW_COMPLETE.json')
    for name, expected in review['artifacts'].items():
        assert sha(HERE / name) == expected
    save(HERE / 'DISTANCES_VERIFIED.json', dict(new_B_distances=36, source_target_hashes_verified=72,
        maximum_absolute_error=max(errors), score_sha256=sha(HERE / 'complete_B.npz'),
        review_sha256=sha(HERE / 'REVIEW_COMPLETE.json'), numerical_overlap_replay_checks=0))
    print('NEW_B_DISTANCES_VERIFIED', len(errors), 'max_abs_error', max(errors), flush=True)


if __name__ == '__main__':
    main()
