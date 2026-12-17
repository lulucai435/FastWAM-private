"""Measure development-set single-edge relevance for a frozen control pool."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from run_pairwise import PROFILE, ROOT, errors, infer
from run_profile import make_model
from run_causal import state_kwargs
from action_cache import provenance, save_actions


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--pool', required=True, type=Path)
    parser.add_argument('--state-ids', required=True, nargs='+', type=int)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(8)
    selected = set(args.state_ids)
    assert len(selected) == len(args.state_ids) and selected <= set(range(108))
    pool = json.loads(args.pool.read_text())
    assert pool['status'] == 'random_pool_frozen_before_relevance_screen'
    candidate_path = Path(pool['candidate_pairs_path'])
    assert sha256(candidate_path) == pool['candidate_pairs_sha256']
    candidates = json.loads(candidate_path.read_text())
    assert candidates['status'] == 'frozen_before_pairwise_inference'
    assert selected and selected <= set(candidates['development_state_ids']), (
        'Single-edge screening may only use declared development states')
    edges = [(int(item['layer']), int(item['head']), item['modality'])
             for item in pool['screen_edges']]
    assert edges == sorted(set(edges)) and edges
    assert all(0 <= layer < 30 and 0 <= head < 24 and modality in ('video', 'action')
               for layer, head, modality in edges)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    cohort = json.loads((ROOT / 'cohort_manifest.json').read_text())
    model, _ = make_model(output)
    csv_path = output / 'single_edge_screen.csv'
    count = 0
    action_archives = {}
    with csv_path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            'state_id', 'task_index', 'episode_index', 'rollout_phase',
            'layer', 'head', 'modality', 'baseline_archive_rmse',
            'whole_rmse', 'prefix24_rmse', 'left_arm_rmse', 'left_gripper_rmse',
            'right_arm_rmse', 'right_gripper_rmse'])
        writer.writeheader()
        for state in cohort['states']:
            state_id = int(state['state_id'])
            if state_id not in selected:
                continue
            with np.load(PROFILE / f'state_{state_id:03d}.npz', allow_pickle=False) as archive:
                kwargs = state_kwargs(archive, model.device, model.torch_dtype)
                archived = archive['reference_action'].copy()
            baseline = infer(model, kwargs, [])
            drift = float(np.sqrt(np.mean((baseline.astype(np.float64) - archived) ** 2)))
            assert np.allclose(baseline, archived, atol=1e-5, rtol=1e-5), drift
            sham = infer(model, kwargs, [(edges[0][0], edges[0][1], 'sham')])
            assert np.array_equal(sham, baseline), f'sham drift at state {state_id}'
            actions = {}
            for layer, head, modality in edges:
                changed = infer(model, kwargs, [(layer, head, modality)])
                actions[layer, head, modality] = changed
                writer.writerow({
                    'state_id': state_id, 'task_index': state['task_index'],
                    'episode_index': state['episode_index'],
                    'rollout_phase': state['rollout_phase'],
                    'layer': layer, 'head': head, 'modality': modality,
                    'baseline_archive_rmse': drift,
                    **errors(baseline, changed),
                })
                count += 1
            stream.flush()
            cache_path = output / f'state_{state_id:03d}_single_actions.npz'
            save_actions(cache_path, state_id, baseline, actions,
                         provenance(PROFILE / f'state_{state_id:03d}.npz', os.environ['FASTWAM_AUDIT_SOURCE']))
            action_archives[str(state_id)] = {'path': str(cache_path), 'sha256': sha256(cache_path)}
            print(json.dumps({'state_id': state_id, 'screened_edges': len(edges),
                              'rows_written': count, 'baseline_archive_rmse': drift}), flush=True)
    assert count == len(selected) * len(edges)
    (output / 'SINGLE_EDGE_SCREEN_COMPLETE.json').write_text(json.dumps({
        'state_ids': sorted(selected), 'edges': len(edges), 'rows': count,
        'pool_sha256': sha256(args.pool), 'sham_parity': 'bitwise',
        'single_action_archives': action_archives,
        'training': False, 'environment_rollouts': 0,
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
