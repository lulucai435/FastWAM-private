"""CPU-only raw-cache reread: fixed-layer A, partial B, all within-task C pairs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import (HERE, RAW, SCORES_SHA, catalog, direct_distance,
                    pair_distances, read, save, sha)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=HERE / 'cpu_v1')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    cat = catalog()
    inventory = read(RAW / 'EXTRACTION_COMPLETE.json')
    records = {}
    for item in inventory['states']:
        p = RAW / item['file']
        assert sha(p) == item['sha256']
        row = read(p)
        assert row['key'] == cat['states'][row['id']]['key']
        records[row['id']] = row
    assert set(records) == set(range(408))
    assert sha(RAW / 'scores.npz') == SCORES_SHA
    with np.load(RAW / 'scores.npz', allow_pickle=False) as data:
        original = data['scores'][:, :, 19, 1, 1].copy()
    transitions = cat['transitions']
    tasks = np.array([f"{t['key'][0]}/task{t['key'][1]}" for t in transitions])
    missing = [s for s in cat['states'] if s['has_next'] and records[s['id']]['current'] is None]
    assert len(missing) == 36 and all(s['key'][-1] == 0 for s in missing)
    controls = [next(s for s in cat['states'] if s['key'][:2] == [suite, task] and s['has_previous'])
                for suite, task in sorted({tuple(s['key'][:2]) for s in missing})]
    save(args.output / 'RECOVERY_INPUTS.json', dict(missing=missing, controls=controls,
         missing_count=36, control_count=12, total_replays=48, environment_steps=0))
    shards = []
    for task_index, task in enumerate(sorted(set(tasks))):
        target = args.output / f'task{task_index:02d}.npz'
        metadata = args.output / f'task{task_index:02d}.json'
        if metadata.exists():
            info = read(metadata)
            assert info['task'] == task and sha(target) == info['scores_sha256']
            shards.append(dict(file=metadata.name, sha256=sha(metadata)))
            print('REUSE_VERIFIED_SHARD', task, flush=True)
            continue
        indices = np.flatnonzero(tasks == task)
        tr = [transitions[i] for i in indices]
        used = {}

        def feature(entry, state_id, kind, seed):
            p = RAW / 'kv' / entry['file']
            assert p.parent == RAW / 'kv'
            assert sha(p) == entry['sha256']
            x = torch.load(p, map_location='cpu', weights_only=True)
            assert x['identity'] == cat['states'][state_id]['key'] == entry['identity']
            assert x['kind'] == entry['kind'] == kind
            assert x['seed'] == entry['seed'] == seed
            tensor = x['kv']
            assert tensor.shape == (30, 2, 98, 3072) and tensor.dtype == torch.bfloat16
            result = tensor[19, 1].float().numpy().copy().reshape(-1)
            assert np.isfinite(result).all()
            used[str(p)] = entry['sha256']
            return result

        current_ids = sorted({t['current_state'] for t in tr} |
                             {t['previous_state'] for t in tr if records[t['previous_state']]['current']})
        currents = {sid: feature(records[sid]['current'], sid, 'current', 71) for sid in current_ids}
        realized = np.stack([currents[t['current_state']] for t in tr])
        b = np.array([direct_distance(currents[t['previous_state']], realized[i])
                      if t['previous_state'] in currents else np.nan for i, t in enumerate(tr)])
        pairwise = np.empty((len(tr), 4, len(tr)), dtype=np.float64)
        max_direct_error = 0.
        for si, seed in enumerate((71, 72, 73, 74)):
            futures = []
            for t in tr:
                sid = t['previous_state']
                entries = records[sid]['future']
                assert [e['seed'] for e in entries] == [71, 72, 73, 74]
                futures.append(feature(entries[si], sid, 'future1', seed))
            futures = np.stack(futures)
            pairwise[:, si, :] = pair_distances(futures, realized)
            # Every matched pair + deterministic off-diagonal samples verify BLAS formula.
            for i in range(len(tr)):
                for j in (i, (i + 1) % len(tr)):
                    expected = direct_distance(futures[i], realized[j])
                    error = abs(expected - pairwise[i, si, j])
                    max_direct_error = max(max_direct_error, error)
                    assert np.isclose(expected, pairwise[i, si, j], atol=2e-12, rtol=2e-10)
            assert np.allclose(pairwise[np.arange(len(tr)), si, np.arange(len(tr))],
                               original[indices, si], atol=2e-12, rtol=2e-10)
            print('TASK_SEED_COMPLETE', task, seed, flush=True)
        np.savez(target, indices=indices, pairwise=pairwise, B=b)
        info = dict(task=task, indices=indices.tolist(), scores_sha256=sha(target),
                    raw_bundles=used, max_direct_error=max_direct_error,
                    missing_B=int(np.isnan(b).sum()), fixed_layer=19, fixed_kind='V',
                    code_sha256=sha(__file__), common_sha256=sha(HERE / 'common.py'),
                    protocol_sha256=sha(HERE / 'PROTOCOL.md'))
        save(metadata, info)
        shards.append(dict(file=metadata.name, sha256=sha(metadata)))
        print('TASK_COMPLETE', task, len(tr), 'missing B', info['missing_B'], flush=True)
    save(args.output / 'CPU_COMPLETE.json', dict(shards=shards, transitions=372,
         B_available=336, B_missing=36, full_audit_complete=False))
    print('CPU_COMPLETE_WITH_B_RECOVERY_PENDING', flush=True)


if __name__ == '__main__':
    main()
