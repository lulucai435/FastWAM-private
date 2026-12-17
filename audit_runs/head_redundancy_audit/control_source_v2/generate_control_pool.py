"""Predeclare random same-layer/modality control pairs before single-edge screening."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def edge(layer: int, head: int, modality: str) -> dict:
    return {'layer': layer, 'head': head, 'modality': modality}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidates', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--alternatives', type=int, default=24)
    parser.add_argument('--seed', type=int, default=20261009)
    args = parser.parse_args()
    assert 1 <= args.alternatives <= 100
    source = json.loads(args.candidates.read_text())
    assert source['status'] == 'frozen_before_pairwise_inference'
    candidates = source['pairs']
    assert 40 <= len(candidates) <= 80
    assert all(pair['kind'] == 'candidate' for pair in candidates)
    rng = random.Random(args.seed)
    pool = []
    screen_edges = set()
    for candidate in candidates:
        e_i, e_j = candidate['edge_i'], candidate['edge_j']
        layer = int(e_i['layer'])
        assert layer == int(e_j['layer'])
        original_heads = {int(e_i['head']), int(e_j['head'])}
        assert len(original_heads) == 2
        for item in (e_i, e_j):
            assert item['modality'] in ('video', 'action')
            screen_edges.add((layer, int(item['head']), item['modality']))
        options = []
        remaining = [head for head in range(24) if head not in original_heads]
        for head_i in remaining:
            for head_j in remaining:
                if head_i == head_j:
                    continue
                if e_i['modality'] == e_j['modality'] and head_i > head_j:
                    continue
                options.append((head_i, head_j))
        assert len(options) >= args.alternatives
        chosen = rng.sample(options, args.alternatives)
        alternatives = []
        for head_i, head_j in chosen:
            control_i = edge(layer, head_i, e_i['modality'])
            control_j = edge(layer, head_j, e_j['modality'])
            alternatives.append({'edge_i': control_i, 'edge_j': control_j})
            screen_edges.add((layer, head_i, e_i['modality']))
            screen_edges.add((layer, head_j, e_j['modality']))
        pool.append({'match_id': candidate['pair_id'], 'alternatives': alternatives})
    result = {
        'status': 'random_pool_frozen_before_relevance_screen',
        'candidate_pairs_path': str(args.candidates.resolve()),
        'candidate_pairs_sha256': sha256(args.candidates),
        'seed': args.seed,
        'alternatives_per_candidate': args.alternatives,
        'pool': pool,
        'screen_edges': [edge(*item) for item in sorted(screen_edges)],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'candidates': len(pool), 'screen_edges': len(screen_edges),
                      'alternatives_per_candidate': args.alternatives}), flush=True)


if __name__ == '__main__':
    main()
