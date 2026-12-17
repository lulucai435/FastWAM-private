"""Freeze stratified same-layer pair candidates from Phase A development states."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path('/data/code/FastWAM/audit_runs/head_aware_robotwin_20260929_v1')
LAYERS = (0, 5, 10, 14, 15, 17, 20, 23, 25, 27, 28, 29)
CATEGORIES = ('high_output', 'low_output', 'mid_output',
              'same_preference', 'different_preference', 'high_attention_low_output')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def development_states():
    cohort = json.loads((ROOT / 'cohort_manifest.json').read_text())
    by_task = defaultdict(list)
    for state in cohort['states']:
        by_task[int(state['task_index'])].append(state)
    assert len(by_task) == 12
    selected = set()
    for task_states in by_task.values():
        episode = min(int(state['episode_index']) for state in task_states)
        rows = [state for state in task_states if int(state['episode_index']) == episode]
        assert {state['rollout_phase'] for state in rows} == {'early', 'middle', 'late'}
        selected.update(int(state['state_id']) for state in rows)
    assert len(selected) == 36
    return selected


def preference_scores(states):
    sums = defaultdict(float)
    counts = defaultdict(int)
    path = ROOT / 'profile_analysis_v1/head_profile_per_state.csv'
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if int(row['state_id']) not in states:
                continue
            key = (int(row['layer']), int(row['head']))
            sums[key] += float(row['specialization'])
            counts[key] += 1
    assert len(counts) == 30 * 24 and set(counts.values()) == {36 * 10}
    return {key: sums[key] / counts[key] for key in counts}, path


def read_summary(path, metric):
    result = {}
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['metric'] != metric:
                continue
            key = (int(row['layer']), int(row['head_i']), int(row['head_j']))
            assert key not in result
            result[key] = {name: float(row[name]) for name in
                           ('mean_cosine', 'state_sd', 'task_sd', 'mean_query_coverage',
                            'norm_i_mean', 'norm_j_mean')}
            result[key]['valid_states'] = int(row['valid_states'])
    assert len(result) == len(LAYERS) * 276
    return result


def percentile_ranks(items, name):
    ranked = sorted(items, key=lambda x: (x[name], x['head_i'], x['head_j']))
    scale = max(1, len(ranked) - 1)
    for index, row in enumerate(ranked):
        row[f'{name}_rank'] = index / scale


def pick_category(items, category, used):
    eligible = [x for x in items if (x['head_i'], x['head_j']) not in used]
    if category == 'high_output':
        eligible = [x for x in eligible if x['output_rank'] >= .70]
        score = lambda x: abs(x['output_rank'] - .80)
    elif category == 'low_output':
        eligible = [x for x in eligible if x['output_rank'] <= .30]
        score = lambda x: abs(x['output_rank'] - .20)
    elif category == 'mid_output':
        eligible = [x for x in eligible if .35 <= x['output_rank'] <= .65]
        score = lambda x: abs(x['output_rank'] - .50)
    elif category == 'same_preference':
        eligible = [x for x in eligible if x['preference_i'] == x['preference_j'] != 'mixed']
        score = lambda x: abs(x['output_rank'] - .50)
    elif category == 'different_preference':
        eligible = [x for x in eligible if {x['preference_i'], x['preference_j']} == {'video', 'action'}]
        score = lambda x: abs(x['output_rank'] - .50)
    elif category == 'high_attention_low_output':
        eligible = [x for x in eligible if x['attention_rank'] >= .75 and x['output_rank'] <= .50]
        score = lambda x: abs(x['attention_rank'] - .85) + abs(x['output_rank'] - .30)
    else:
        raise ValueError(category)
    if not eligible:
        return None
    return min(eligible, key=lambda x: (score(x), x['head_i'], x['head_j']))


def edge_modality(preference):
    # Select the lower-density modality edge for training-free pruning.
    return 'action' if preference >= 0 else 'video'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    complete = json.loads((args.analysis / 'DIVERSITY_ANALYSIS_COMPLETE.json').read_text())
    states = development_states()
    assert complete['states'] == 36 and tuple(complete['layers']) == LAYERS
    assert complete['state_ids'] == sorted(states), 'Analysis must use development episode only'
    preference, profile_path = preference_scores(states)
    attention_path = args.analysis / 'attention_similarity.csv'
    projected_path = args.analysis / 'projected_output_similarity.csv'
    attention = read_summary(attention_path, 'attention_cosine')
    output = read_summary(projected_path, 'pre_cosine')
    by_layer = defaultdict(list)
    for (layer, head_i, head_j), attn in attention.items():
        out = output[(layer, head_i, head_j)]
        if (out['valid_states'] < 30 or out['mean_query_coverage'] < .95
                or not math.isfinite(attn['mean_cosine'])
                or not math.isfinite(out['mean_cosine'])):
            continue
        s_i, s_j = preference[(layer, head_i)], preference[(layer, head_j)]
        classify = lambda s: 'mixed' if abs(s) < .1 else ('video' if s > 0 else 'action')
        by_layer[layer].append({
            'layer': layer, 'head_i': head_i, 'head_j': head_j,
            'attention': attn['mean_cosine'], 'output': out['mean_cosine'],
            'output_task_sd': out['task_sd'], 'output_state_sd': out['state_sd'],
            'output_valid_states': out['valid_states'],
            'output_query_coverage': out['mean_query_coverage'],
            'specialization_i': s_i, 'specialization_j': s_j,
            'preference_i': classify(s_i), 'preference_j': classify(s_j),
        })
    assert set(by_layer) == set(LAYERS)
    selected = []
    coverage = {}
    for layer in LAYERS:
        items = by_layer[layer]
        assert len(items) >= 40, (layer, len(items))
        percentile_ranks(items, 'attention')
        percentile_ranks(items, 'output')
        used = set()
        for category in CATEGORIES:
            item = pick_category(items, category, used)
            coverage[f'{layer}:{category}'] = item is not None
            if item is None:
                continue
            used.add((item['head_i'], item['head_j']))
            selected.append(dict(item, category=category))
    assert 40 <= len(selected) <= 80, len(selected)
    assert all(coverage[f'{layer}:{category}'] for layer in LAYERS
               for category in ('high_output', 'low_output', 'mid_output'))
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    pairs, flat_rows = [], []
    for index, row in enumerate(selected):
        pair_id = f"P{index:03d}_L{row['layer']:02d}"
        edge_i = {'layer': row['layer'], 'head': row['head_i'],
                  'modality': edge_modality(row['specialization_i'])}
        edge_j = {'layer': row['layer'], 'head': row['head_j'],
                  'modality': edge_modality(row['specialization_j'])}
        pairs.append({'pair_id': pair_id, 'kind': 'candidate', 'match_id': '',
                      'category': row['category'], 'edge_i': edge_i, 'edge_j': edge_j})
        flat_rows.append(dict(pair_id=pair_id, **row,
                              removed_modality_i=edge_i['modality'],
                              removed_modality_j=edge_j['modality']))
    with (output_dir / 'candidate_pairs.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat_rows[0]))
        writer.writeheader()
        writer.writerows(flat_rows)
    frozen = {
        'status': 'frozen_before_pairwise_inference',
        'pair_selection_source': str(args.analysis.resolve()),
        'development_state_ids': sorted(states),
        'source_hashes': {str(path): sha256(path) for path in
                          (attention_path, projected_path, profile_path, Path(__file__))},
        'rule': {'layers': LAYERS, 'categories': CATEGORIES,
                 'minimum_valid_states': 30, 'minimum_query_coverage': .95,
                 'high_output_rank': [.70, 1.0], 'low_output_rank': [0, .30],
                 'mixed_specialization_abs_threshold': .1,
                 'selection': 'deterministic target percentiles; no pairwise effects used'},
        'category_coverage': coverage,
        'pairs': pairs,
    }
    (output_dir / 'candidate_pairs.json').write_text(json.dumps(frozen, indent=2) + '\n')
    print(json.dumps({'pairs': len(pairs), 'layers': len(LAYERS),
                      'category_coverage': coverage}, indent=2), flush=True)


if __name__ == '__main__':
    main()
