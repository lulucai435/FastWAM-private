"""Freeze controls matched on development-set single-edge action error."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(item: dict) -> tuple[int, int, str]:
    return int(item['layer']), int(item['head']), item['modality']


def read_screen(path: Path, expected: set[tuple[int, int, str]]) -> tuple[dict, list[int]]:
    measurements = defaultdict(dict)
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            edge = key(row)
            state = int(row['state_id'])
            value = float(row['whole_rmse'])
            assert edge in expected and state not in measurements[edge]
            assert math.isfinite(value) and value >= 0
            measurements[edge][state] = value
    assert set(measurements) == expected, sorted(expected - set(measurements))
    state_sets = {tuple(sorted(rows)) for rows in measurements.values()}
    assert len(state_sets) == 1, 'Every screened edge must use the same frozen states'
    states = list(state_sets.pop())
    assert states
    return {edge: sum(values.values()) / len(states)
            for edge, values in measurements.items()}, states


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--pool', required=True, type=Path)
    parser.add_argument('--screen', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--maximum_log10_gap', type=float, default=math.log10(2))
    parser.add_argument('--noise_floor', type=float, default=1e-5)
    args = parser.parse_args()
    assert args.maximum_log10_gap > 0 and args.noise_floor > 0
    pool = json.loads(args.pool.read_text())
    assert pool['status'] == 'random_pool_frozen_before_relevance_screen'
    candidate_path = Path(pool['candidate_pairs_path'])
    assert sha256(candidate_path) == pool['candidate_pairs_sha256']
    source = json.loads(candidate_path.read_text())
    candidates = source['pairs']
    by_id = {pair['pair_id']: pair for pair in candidates}
    assert len(by_id) == len(candidates) == len(pool['pool'])
    expected = {key(item) for item in pool['screen_edges']}
    relevance, states = read_screen(args.screen, expected)
    assert set(states) <= set(source['development_state_ids']), 'Confirmation states cannot select controls'
    controls, diagnostics = [], []
    for entry in pool['pool']:
        match_id = entry['match_id']
        candidate = by_id[match_id]
        target = [relevance[key(candidate[name])] for name in ('edge_i', 'edge_j')]
        ranked = []
        for index, alternative in enumerate(entry['alternatives']):
            orientations = [alternative]
            if alternative['edge_i']['modality'] == alternative['edge_j']['modality']:
                orientations.append({'edge_i': alternative['edge_j'], 'edge_j': alternative['edge_i']})
            for swapped, oriented in enumerate(orientations):
                for name in ('edge_i', 'edge_j'):
                    assert oriented[name]['layer'] == candidate[name]['layer']
                    assert oriented[name]['modality'] == candidate[name]['modality']
                observed = [relevance[key(oriented[name])] for name in ('edge_i', 'edge_j')]
                gaps = [abs(math.log10((other + args.noise_floor) /
                                       (original + args.noise_floor)))
                        for original, other in zip(target, observed)]
                ranked.append((max(gaps), sum(gaps), index, swapped, observed, gaps, oriented))
        best = min(ranked)
        max_gap, total_gap, index, swapped, observed, gaps, alternative = best
        assert max_gap <= args.maximum_log10_gap, (
            f'No relevance-matched control for {match_id}: best log10 gap {max_gap:.3f}. '
            'Expand the predeclared random pool, screen it, then freeze again.')
        control = {'pair_id': f'C_{match_id}', 'kind': 'matched_random_control',
                   'match_id': match_id, **alternative}
        controls.append(control)
        diagnostics.append({'candidate_pair_id': match_id, 'control_pair_id': control['pair_id'],
                            'pool_index': index, 'same_modality_swapped': bool(swapped),
                            'candidate_i_relevance': target[0],
                            'candidate_j_relevance': target[1],
                            'control_i_relevance': observed[0],
                            'control_j_relevance': observed[1],
                            'i_log10_gap': gaps[0], 'j_log10_gap': gaps[1],
                            'total_log10_gap': total_gap})
    assert len(controls) == len(candidates)
    result = dict(source)
    result['pairs'] = candidates + controls
    result['matched_control_selection'] = {
        'random_pool_path': str(args.pool.resolve()), 'random_pool_sha256': sha256(args.pool),
        'single_edge_screen_path': str(args.screen.resolve()),
        'single_edge_screen_sha256': sha256(args.screen), 'development_state_ids': states,
        'relevance_metric': 'mean whole_rmse across screened development states',
        'noise_floor': args.noise_floor, 'maximum_log10_gap': args.maximum_log10_gap,
        'rule': 'try both assignments for same-modality pairs; minimize maximum log10 relevance gap, total gap, frozen pool index, then swap flag',
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    diagnostic_path = args.output.with_suffix('.matching.csv')
    with diagnostic_path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(diagnostics[0]))
        writer.writeheader()
        writer.writerows(diagnostics)
    print(json.dumps({'candidate_pairs': len(candidates), 'matched_controls': len(controls),
                      'development_states': len(states), 'largest_log10_gap': max(
                          max(row['i_log10_gap'], row['j_log10_gap']) for row in diagnostics)}), flush=True)


if __name__ == '__main__':
    main()
