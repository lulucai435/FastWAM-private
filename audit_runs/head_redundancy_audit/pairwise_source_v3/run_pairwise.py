"""Full/single/joint frozen RoboTwin edge interventions on frozen pair lists."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from edge_hooks import remove_edges
from run_profile import make_model
from run_causal import state_kwargs
from action_cache import load_actions, provenance


ROOT = Path('/data/code/FastWAM/audit_runs/head_aware_robotwin_20260929_v1')
PROFILE = ROOT / 'profile_analysis_v1/raw_attention'
SPLITS = {
    'whole': (slice(None), slice(None)),
    'prefix24': (slice(0, 24), slice(None)),
    'left_arm': (slice(None), slice(0, 6)),
    'left_gripper': (slice(None), slice(6, 7)),
    'right_arm': (slice(None), slice(7, 13)),
    'right_gripper': (slice(None), slice(13, 14)),
}
PAIR_FIELDS = ('pair_id', 'kind', 'match_id', 'state_id', 'task_index',
               'episode_index', 'rollout_phase', 'layer', 'head_i', 'modality_i',
               'head_j', 'modality_j')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def parse_edge(value):
    assert set(value) == {'layer', 'head', 'modality'}
    edge = (int(value['layer']), int(value['head']), str(value['modality']))
    assert 0 <= edge[0] < 30 and 0 <= edge[1] < 24
    assert edge[2] in ('video', 'action')
    return edge


def load_pairs(path: Path):
    payload = json.loads(path.read_text())
    assert payload['status'] == 'frozen_before_pairwise_inference'
    assert payload['pair_selection_source']
    pairs = payload['pairs']
    assert pairs and len({x['pair_id'] for x in pairs}) == len(pairs)
    result = []
    for item in pairs:
        edge_i, edge_j = parse_edge(item['edge_i']), parse_edge(item['edge_j'])
        assert edge_i[0] == edge_j[0], 'Only same-layer pairs are allowed'
        assert edge_i[:2] != edge_j[:2], 'Pairs must use distinct heads'
        assert item['kind'] in ('candidate', 'matched_random_control')
        result.append(dict(pair_id=str(item['pair_id']), kind=item['kind'],
                           match_id=str(item.get('match_id', '')),
                           edge_i=edge_i, edge_j=edge_j))
    candidates = {x['pair_id']: x for x in result if x['kind'] == 'candidate'}
    controls = [x for x in result if x['kind'] == 'matched_random_control']
    assert 40 <= len(candidates) <= 80
    assert len(controls) == len(candidates), 'Freeze one matched control per candidate before joint inference'
    assert {x['match_id'] for x in controls} == set(candidates)
    selection = payload['matched_control_selection']
    assert set(selection['development_state_ids']) <= set(payload['development_state_ids'])
    for label in ('random_pool', 'single_edge_screen'):
        assert sha256(Path(selection[f'{label}_path'])) == selection[f'{label}_sha256']
    for control in controls:
        assert control['match_id'] in candidates, control['match_id']
        candidate = candidates[control['match_id']]
        assert control['edge_i'][0] == candidate['edge_i'][0]
        assert sorted((control['edge_i'][2], control['edge_j'][2])) == sorted(
            (candidate['edge_i'][2], candidate['edge_j'][2]))
        assert {control['edge_i'][:2], control['edge_j'][:2]}.isdisjoint(
            {candidate['edge_i'][:2], candidate['edge_j'][:2]})
    return result


def rmse(array):
    values = np.asarray(array, dtype=np.float64)
    assert values.size and np.isfinite(values).all()
    return float(np.sqrt(np.mean(values ** 2)))


def errors(reference, prediction):
    assert reference.shape == prediction.shape == (32, 14)
    difference = np.asarray(prediction, dtype=np.float64) - reference
    return {f'{name}_rmse': rmse(difference[rows, cols])
            for name, (rows, cols) in SPLITS.items()}


def interaction(reference, action_i, action_j, action_ij):
    residual = np.asarray(action_ij, dtype=np.float64) - action_i - action_j + reference
    return {f'{name}_interaction_rmse': rmse(residual[rows, cols])
            for name, (rows, cols) in SPLITS.items()}


def infer(model, kwargs, edges):
    with torch.inference_mode(), remove_edges(model, edges) as counts:
        action = model.infer_action(**kwargs)['action'].detach().cpu().float().numpy()
    assert action.shape == (32, 14) and np.isfinite(action).all()
    assert all(count == 10 for count in counts.values()), counts
    return action


def state_actions(model, state, pairs, cached_path=None):
    state_id = int(state['state_id'])
    archive_path = PROFILE / f'state_{state_id:03d}.npz'
    with np.load(archive_path, allow_pickle=False) as archive:
        kwargs = state_kwargs(archive, model.device, model.torch_dtype)
        archived = archive['reference_action'].copy()
    baseline = infer(model, kwargs, [])
    baseline_drift = rmse(baseline - archived)
    assert np.allclose(baseline, archived, atol=1e-5, rtol=1e-5), baseline_drift
    cache = {}
    unique_heads = {(edge[0], edge[1]) for pair in pairs
                    for edge in (pair['edge_i'], pair['edge_j'])}
    for layer, head in sorted(unique_heads):
        sham = infer(model, kwargs, [(layer, head, 'sham')])
        assert np.array_equal(sham, baseline), f'sham drift in state {state_id}, {(layer, head)}'
    if cached_path is not None:
        required = sorted({edge for pair in pairs for edge in (pair['edge_i'], pair['edge_j'])})
        cache = load_actions(cached_path, state_id, baseline,
                             provenance(archive_path, os.environ['FASTWAM_AUDIT_SOURCE']), required)
        replay = infer(model, kwargs, [required[0]])
        assert np.array_equal(replay, cache[required[0]]), 'Cached single-edge replay drift'
    for pair in pairs:
        for edge in (pair['edge_i'], pair['edge_j']):
            if edge not in cache:
                cache[edge] = infer(model, kwargs, [edge])
    return kwargs, baseline, cache, baseline_drift


def write_csv(path, rows):
    assert rows
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--state-ids', type=int, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--single-cache-dirs', nargs='*', type=Path, default=[])
    args = parser.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(8)
    selected = set(args.state_ids)
    assert len(selected) == len(args.state_ids) and selected <= set(range(108))
    pairs = load_pairs(args.pairs)
    cached_paths = {}
    payload = json.loads(args.pairs.read_text())
    for directory in args.single_cache_dirs:
        marker = json.loads((directory / 'SINGLE_EDGE_SCREEN_COMPLETE.json').read_text())
        assert marker['sham_parity'] == 'bitwise'
        assert marker['pool_sha256'] == payload['matched_control_selection']['random_pool_sha256']
        assert set(map(int, marker['single_action_archives'])) == set(marker['state_ids'])
        for key, entry in marker['single_action_archives'].items():
            state_id = int(key)
            assert state_id not in cached_paths
            path = Path(entry['path'])
            assert sha256(path) == entry['sha256']
            cached_paths[state_id] = path
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    cohort = json.loads((ROOT / 'cohort_manifest.json').read_text())
    model, _ = make_model(output)
    single_rows, pair_rows, interaction_rows = [], [], []
    for state in cohort['states']:
        if state['state_id'] not in selected:
            continue
        kwargs, baseline, cache, baseline_drift = state_actions(model, state, pairs, cached_paths.get(int(state['state_id'])))
        state_fields = {key: state[key] for key in
                        ('state_id', 'task_index', 'episode_index', 'rollout_phase')}
        for edge, changed in sorted(cache.items()):
            single_rows.append(dict(**state_fields, layer=edge[0], head=edge[1],
                                    modality=edge[2], **errors(baseline, changed)))
        for pair in pairs:
            edge_i, edge_j = pair['edge_i'], pair['edge_j']
            joint = infer(model, kwargs, [edge_i, edge_j])
            info = dict(pair_id=pair['pair_id'], kind=pair['kind'], match_id=pair['match_id'],
                        **state_fields, layer=edge_i[0], head_i=edge_i[1], modality_i=edge_i[2],
                        head_j=edge_j[1], modality_j=edge_j[2])
            pair_rows.append(dict(**info, baseline_archive_rmse=baseline_drift,
                                  **{f'i_{k}': v for k, v in errors(baseline, cache[edge_i]).items()},
                                  **{f'j_{k}': v for k, v in errors(baseline, cache[edge_j]).items()},
                                  **{f'joint_{k}': v for k, v in errors(baseline, joint).items()}))
            interaction_rows.append(dict(**info,
                                         **interaction(baseline, cache[edge_i], cache[edge_j], joint)))
        print(json.dumps({'state_id': state['state_id'], 'pairs': len(pairs),
                          'unique_single_edges': len(cache), 'baseline_archive_rmse': baseline_drift}),
              flush=True)
    write_csv(output / 'single_edge_results.csv', single_rows)
    write_csv(output / 'pairwise_results.csv', pair_rows)
    write_csv(output / 'pairwise_interaction.csv', interaction_rows)
    (output / 'PAIRWISE_COMPLETE.json').write_text(json.dumps({
        'states': sorted(selected), 'pairs': len(pairs),
        'single_rows': len(single_rows), 'pair_rows': len(pair_rows),
        'interaction_rows': len(interaction_rows), 'pair_list_sha256': sha256(args.pairs),
        'reused_single_cache_states': sorted(selected & set(cached_paths)),
        'sham_parity': 'bitwise', 'training': False, 'environment_rollouts': 0,
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
