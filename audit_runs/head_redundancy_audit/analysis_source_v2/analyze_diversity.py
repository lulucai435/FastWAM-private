"""Aggregate paired RoboTwin head cosines; run on an SCO CPU worker."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


LAYERS = (0, 5, 10, 14, 15, 17, 20, 23, 25, 27, 28, 29)
METRICS = ('attention_cosine', 'pre_cosine', 'gated_cosine')
ROOT = Path('/data/code/FastWAM/audit_runs/head_aware_robotwin_20260929_v1')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def state_rows(path: Path, state: dict):
    with np.load(path, allow_pickle=False) as archive:
        assert int(archive['state_id']) == int(state['state_id'])
        assert int(archive['task_index']) == int(state['task_index'])
        assert int(archive['episode_index']) == int(state['episode_index'])
        assert str(archive['rollout_phase'].item()) == state['rollout_phase']
        assert tuple(archive['layers'].tolist()) == LAYERS
        arrays = {name: archive[name] for name in METRICS}
        norms = {name: archive[name] for name in ('pre_norm', 'gated_norm')}
        valid = {name: archive[name] for name in ('pre_valid', 'gated_valid')}
        error = archive['projection_decomposition_relative_error']
        assert error.shape == (10, len(LAYERS)) and np.isfinite(error).all()
        assert np.all(error >= 0) and float(error.max()) < 1e-4
    assert all(value.shape == (10, len(LAYERS), 32, 24) for value in norms.values())
    assert all(value.shape == (10, len(LAYERS), 32, 24) and value.dtype == np.bool_
               for value in valid.values())
    assert all(np.isfinite(value).all() for value in (*arrays.values(), *norms.values()))
    for metric, values in arrays.items():
        assert values.shape == (10, len(LAYERS), 32, 24, 24)
        for li, layer in enumerate(LAYERS):
            for left in range(24):
                for right in range(left + 1, 24):
                    cells = values[:, li, :, left, right]
                    if metric == 'attention_cosine':
                        mask = np.ones(cells.shape, dtype=bool)
                        norm_left = norm_right = float('nan')
                    else:
                        kind = 'pre' if metric == 'pre_cosine' else 'gated'
                        mask = valid[f'{kind}_valid'][:, li, :, left] & valid[f'{kind}_valid'][:, li, :, right]
                        norm_left = float(np.mean(norms[f'{kind}_norm'][:, li, :, left]))
                        norm_right = float(np.mean(norms[f'{kind}_norm'][:, li, :, right]))
                    included = cells[mask]
                    yield {
                        'state_id': int(state['state_id']),
                        'task_index': int(state['task_index']),
                        'episode_index': int(state['episode_index']),
                        'rollout_phase': state['rollout_phase'],
                        'layer': layer, 'head_i': left, 'head_j': right,
                        'metric': metric, 'valid_queries': int(mask.sum()),
                        'query_coverage': float(mask.mean()),
                        'mean_cosine': float(included.mean()) if included.size else float('nan'),
                        'norm_i_mean': norm_left, 'norm_j_mean': norm_right,
                    }


def aggregate(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['metric'], row['layer'], row['head_i'], row['head_j'])].append(row)
    result = []
    for (metric, layer, head_i, head_j), entries in sorted(grouped.items()):
        kept = [x for x in entries if np.isfinite(x['mean_cosine'])]
        task_means = [np.mean([x['mean_cosine'] for x in kept if x['task_index'] == task])
                      for task in sorted({x['task_index'] for x in kept})]
        result.append({
            'metric': metric, 'layer': layer, 'head_i': head_i, 'head_j': head_j,
            'states': len(entries), 'valid_states': len(kept),
            'mean_cosine': float(np.mean([x['mean_cosine'] for x in kept])) if kept else float('nan'),
            'state_sd': float(np.std([x['mean_cosine'] for x in kept])) if kept else float('nan'),
            'task_sd': float(np.std(task_means)) if task_means else float('nan'),
            'mean_query_coverage': float(np.mean([x['query_coverage'] for x in entries])),
            'norm_i_mean': float(np.mean([x['norm_i_mean'] for x in kept])) if kept else float('nan'),
            'norm_j_mean': float(np.mean([x['norm_j_mean'] for x in kept])) if kept else float('nan'),
        })
    return result


def write_csv(path: Path, rows):
    assert rows
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture-dirs', nargs='+', type=Path, required=True)
    parser.add_argument('--state-ids', nargs='+', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    requested = set(args.state_ids)
    assert len(requested) == len(args.state_ids) and requested <= set(range(108))
    cohort = json.loads((ROOT / 'cohort_manifest.json').read_text())
    state_map = {int(x['state_id']): x for x in cohort['states']}
    files = {}
    for directory in args.capture_dirs:
        capture = json.loads((directory / 'DIVERSITY_CAPTURE_COMPLETE.json').read_text())
        assert capture['observer_parity'] == 'bitwise'
        assert tuple(capture['layers']) == LAYERS
        assert capture['states'] == len(capture['state_ids'])
        actual = {int(path.stem.split('_')[-1]) for path in directory.glob('state_*.npz')}
        assert actual == set(capture['state_ids'])
        for path in directory.glob('state_*.npz'):
            state_id = int(path.stem.split('_')[-1])
            assert state_id not in files, f'duplicate capture: {state_id}'
            files[state_id] = path
    assert requested <= set(files), sorted(requested - set(files))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for state_id in sorted(requested):
        rows.extend(state_rows(files[state_id], state_map[state_id]))
    assert len(rows) == len(requested) * len(LAYERS) * 276 * len(METRICS)
    write_csv(output / 'per_state_pair_similarity.csv', rows)
    summary = aggregate(rows)
    write_csv(output / 'attention_similarity.csv',
              [x for x in summary if x['metric'] == 'attention_cosine'])
    write_csv(output / 'projected_output_similarity.csv',
              [x for x in summary if x['metric'] != 'attention_cosine'])
    (output / 'DIVERSITY_ANALYSIS_COMPLETE.json').write_text(json.dumps({
        'states': len(requested), 'state_ids': sorted(requested), 'layers': list(LAYERS),
        'same_layer_pairs': len(LAYERS) * 276, 'metrics': METRICS,
        'state_rows': len(rows), 'summary_rows': len(summary),
        'candidate_pairs_frozen': False,
        'input_archives': {str(files[state_id].resolve()): sha256(files[state_id])
                           for state_id in sorted(requested)},
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
