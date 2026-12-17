"""Independent original-label and representative raw C/B arithmetic checks.

All raw bundles were read and hashed by compute_controls; this audit additionally
verifies original action labels, donor constraints for every assignment, selected
raw off-diagonal C pairs and all saved per-task shard coverage. It does not claim
to independently reread all 64*372*4 raw pairs.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from common import HERE, RAW, catalog, read, save, sha


def scalar(x, y):
    # Direct subtraction, independent of the BLAS norm/dot identity in production.
    delta = x - y
    return float(np.sqrt(np.sum(delta * delta)) / max(float(np.sqrt(np.sum(y * y))), 1e-12))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cpu', type=Path, default=HERE / 'cpu_v1')
    args = parser.parse_args()
    torch.set_num_threads(2)
    cat = catalog()
    tr = cat['transitions']
    actions = {}
    for s in cat['states']:
        assert sha(s['file']) == s['sha256']
        with np.load(s['file'], allow_pickle=False) as data:
            a = data['normalized_action'].copy()
        assert a.shape == (32, 7) and a.dtype == np.float32 and np.isfinite(a).all()
        actions[s['id']] = a
    for t in tr:
        p, c = cat['states'][t['previous_state']], cat['states'][t['current_state']]
        assert p['key'][:3] == c['key'][:3] and c['env_step'] - p['env_step'] == 16
        assert c['key'] == t['key'] and c['key'][-1] == p['key'][-1] + 1
        old, new = actions[t['previous_state']], actions[t['current_state']]
        assert float(np.sqrt(np.mean((old[16:20] - new[:4]) ** 2))) == t['k4_rmse']
        assert float(np.sqrt(np.mean((old[16:32] - new[:16]) ** 2))) == t['full16_rmse']
        assert bool(t['k4_rmse'] < .1) == t['reliable']
    print('ORIGINAL_LABELS_VERIFIED', len(tr), flush=True)
    complete = read(args.cpu / 'CPU_COMPLETE.json')
    with np.load(args.cpu / 'fixed_scores.npz', allow_pickle=False) as data:
        scores = {k: data[k].copy() for k in data.files}
    assert scores['transition_keys'].tolist() == [str(t['key']) for t in tr]
    assert scores['assignment_seeds'].tolist() == list(range(1000, 1064))
    donors = scores['donors']
    assert donors.shape == (64, 372) and scores['C'].shape == (64, 372)
    for si in range(64):
        for i, j in enumerate(donors[si]):
            assert i != j and 0 <= j < len(tr)
            assert tr[i]['key'][:2] == tr[j]['key'][:2]
            assert tr[i]['key'][2] != tr[j]['key'][2]
    raw_cache = {}

    def load(sid, kind, seed=71):
        key = sid, kind, seed
        if key not in raw_cache:
            state = read(RAW / f'state{sid:04d}.json')
            entry = state['current'] if kind == 'current' else next(e for e in state['future'] if e['seed'] == seed)
            assert entry is not None
            path = RAW / 'kv' / entry['file']
            assert sha(path) == entry['sha256']
            obj = torch.load(path, map_location='cpu', weights_only=True)
            assert obj['identity'] == cat['states'][sid]['key'] and obj['kind'] == kind
            raw_cache[key] = obj['kv'][19, 1].double().numpy().copy().ravel()
        return raw_cache[key]

    examples = []
    seen = []
    for item in complete['shards']:
        meta_path = args.cpu / item['file']
        assert sha(meta_path) == item['sha256']
        meta = read(meta_path)
        with np.load(meta_path.with_suffix('.npz'), allow_pickle=False) as data:
            ids = data['indices']
        seen.extend(ids.tolist())
        # One true source/target and four-noise wrong-pair sample per task.
        i = int(ids[0])
        j = int(donors[0, i])
        y = load(tr[i]['current_state'], 'current')
        values = [scalar(load(tr[j]['previous_state'], 'future1', seed), y) for seed in (71, 72, 73, 74)]
        assert np.isclose(np.mean(values), scores['C'][0, i], rtol=2e-10, atol=2e-12)
        # Check B at a noninitial source independently of main common.direct_distance.
        bi = next(int(x) for x in ids if np.isfinite(scores['B_partial'][x]))
        bt = tr[bi]
        b_value = scalar(load(bt['previous_state'], 'current'), load(bt['current_state'], 'current'))
        assert np.isclose(b_value, scores['B_partial'][bi], rtol=2e-10, atol=2e-12)
        examples.append(dict(task=meta['task'], target=i, wrong_donor=j, direct_C_mean4=float(np.mean(values)),
                             B_index=bi, direct_B=b_value))
        raw_cache.clear()
        print('RAW_CONTROL_SAMPLE_VERIFIED', meta['task'], flush=True)
    assert sorted(seen) == list(range(372))
    missing = np.flatnonzero(~np.isfinite(scores['B_partial']))
    assert len(missing) == 36
    assert all(cat['states'][tr[i]['previous_state']]['key'][-1] == 0 for i in missing)
    assert len({tuple(tr[i]['key'][:3]) for i in missing}) == 36
    save(args.cpu / 'CPU_VERIFIED.json', dict(original_states_hashed=408, original_labels_recomputed=372,
         assignments_verified=64, donor_pairs_checked=64 * 372, raw_sample_tasks=12,
         raw_C_distances_recomputed=48, raw_B_distances_recomputed=12, examples=examples,
         score_file_sha256=sha(args.cpu / 'fixed_scores.npz'),
         summary_sha256=sha(args.cpu / 'PARTIAL_SUMMARY.json'),
         verification_code_sha256=sha(__file__), full_audit_complete=False, missing_current_states=36))
    print('CPU_VERIFIED_WITH_36_B_CACHES_PENDING', flush=True)


if __name__ == '__main__':
    main()
