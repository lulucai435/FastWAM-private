"""Task-aware descriptive and predictive Phase B analysis; execute on SCO CPU."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SPLITS = ('whole', 'prefix24', 'left_arm', 'left_gripper', 'right_arm', 'right_gripper')
SIMILARITIES = ('attention_cosine', 'pre_cosine', 'gated_cosine')
FLOOR = 1e-5


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    assert rows
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rank(values):
    order = np.argsort(values, kind='stable')
    result = np.empty(len(values), dtype=float)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        result[order[start:end]] = (start + end - 1) / 2
        start = end
    return result


def spearman(left, right):
    left, right = np.asarray(left, float), np.asarray(right, float)
    assert np.isfinite(left).all() and np.isfinite(right).all()
    if len(left) < 3 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return None
    return float(np.corrcoef(rank(left), rank(right))[0, 1])


def fit_ridge(train_x, train_y):
    # Fixed alpha=1, with all transformations fit on the training tasks only.
    center, scale = train_x.mean(axis=0), train_x.std(axis=0)
    scale[scale < 1e-12] = 1
    train = np.column_stack([np.ones(len(train_x)), (train_x - center) / scale])
    penalty = np.eye(train.shape[1])
    penalty[0, 0] = 0
    coefficient = np.linalg.solve(train.T @ train + penalty, train.T @ train_y)
    return {'center': center.tolist(), 'scale': scale.tolist(), 'coefficient': coefficient.tolist()}


def predict_ridge(model, test_x):
    test = np.column_stack([np.ones(len(test_x)), (test_x - model['center']) / model['scale']])
    return test @ np.asarray(model['coefficient'])


def load_rows(args):
    payload = json.loads(args.pairs.read_text())
    assert payload['status'] == 'frozen_before_pairwise_inference'
    assert 'matched_control_selection' in payload
    assert args.diversity.resolve() == Path(payload['pair_selection_source']).resolve()
    for path, expected_hash in payload['source_hashes'].items():
        assert digest(Path(path)) == expected_hash, path
    pairs = {p['pair_id']: p for p in payload['pairs']}
    assert len(pairs) == len(payload['pairs'])
    similarity = {}
    for filename in ('attention_similarity.csv', 'projected_output_similarity.csv'):
        for row in read_csv(args.diversity / filename):
            key = (row['metric'], int(row['layer']), int(row['head_i']), int(row['head_j']))
            assert key not in similarity
            similarity[key] = float(row['mean_cosine'])
    rows, seen_states, input_hashes = [], set(), {}
    for directory in args.causal_dirs:
        marker = json.loads((directory / 'PAIRWISE_COMPLETE.json').read_text())
        assert marker['pair_list_sha256'] == digest(args.pairs)
        assert marker['sham_parity'] == 'bitwise' and marker['pairs'] == len(pairs)
        states = set(marker['states'])
        assert states and not states & seen_states, 'Duplicate state shards'
        seen_states |= states
        joint = read_csv(directory / 'pairwise_results.csv')
        residual = read_csv(directory / 'pairwise_interaction.csv')
        singles = read_csv(directory / 'single_edge_results.csv')
        assert len(joint) == marker['pair_rows'] == len(states) * len(pairs)
        assert len(residual) == marker['interaction_rows'] == len(joint)
        assert len(singles) == marker['single_rows']
        pair_key = lambda row: (row['pair_id'], int(row['state_id']))
        residual_map = {pair_key(row): row for row in residual}
        assert len(residual_map) == len(residual)
        single_map = {(int(r['state_id']), int(r['layer']), int(r['head']), r['modality']): r for r in singles}
        assert len(single_map) == len(singles)
        expected = {(pair_id, sid) for pair_id in pairs for sid in states}
        assert {pair_key(r) for r in joint} == set(residual_map) == expected
        for row in joint:
            pair = pairs[row['pair_id']]
            for label in ('i', 'j'):
                edge = pair[f'edge_{label}']
                assert int(row['layer']) == edge['layer']
                assert int(row[f'head_{label}']) == edge['head']
                assert row[f'modality_{label}'] == edge['modality']
            assert row['kind'] == pair['kind'] and row['match_id'] == pair.get('match_id', '')
            out = dict(row)
            for name, value in residual_map[pair_key(row)].items():
                if name.endswith('_interaction_rmse'):
                    out[name] = float(value)
                else:
                    assert row[name] == value
            for split in SPLITS:
                for label in ('i', 'j', 'joint'):
                    name = f'{label}_{split}_rmse'
                    out[name] = float(row[name])
                    assert np.isfinite(out[name]) and out[name] >= 0
                name = f'{split}_interaction_rmse'
                assert np.isfinite(out[name]) and out[name] >= 0
                for label in ('i', 'j'):
                    edge = pair[f'edge_{label}']
                    single = single_map[int(row['state_id']), edge['layer'], edge['head'], edge['modality']]
                    assert np.isclose(float(single[f'{split}_rmse']), out[f'{label}_{split}_rmse'], atol=1e-12, rtol=1e-10)
            left, right = sorted((int(row['head_i']), int(row['head_j'])))
            for metric in SIMILARITIES:
                out[metric] = similarity[metric, int(row['layer']), left, right]
                assert np.isfinite(out[metric])
            rows.append(out)
        for filename in ('PAIRWISE_COMPLETE.json', 'pairwise_results.csv', 'pairwise_interaction.csv', 'single_edge_results.csv'):
            path = directory / filename
            input_hashes[str(path.resolve())] = digest(path)
    development = set(payload['development_state_ids'])
    assert (seen_states <= development if args.cohort_label == 'development' else seen_states.isdisjoint(development))
    return rows, input_hashes


def analyze_predictions(rows, frozen=None):
    tasks = np.asarray([int(row['task_index']) for row in rows])
    layers = frozen['layers'] if frozen else sorted({int(row['layer']) for row in rows})
    assert {int(row['layer']) for row in rows} <= set(layers)
    task_ids = sorted(set(tasks))
    assert len(task_ids) >= 3
    layer_x = np.array([[int(row['layer']) == layer for layer in layers[1:]] for row in rows], float)
    modality_x = np.array([[sum(row[f'modality_{k}'] == 'video' for k in ('i', 'j')) == count for count in (1, 2)] for row in rows], float)
    simulation_x = {metric: np.asarray([row[metric] for row in rows], float)[:, None] for metric in SIMILARITIES}
    records = []
    fitted = {'layers': layers, 'models': {}, 'floor': FLOOR, 'ridge_alpha': 1.0}
    if frozen:
        assert frozen['floor'] == FLOOR and frozen['ridge_alpha'] == 1.0
    for split in SPLITS:
        single_x = np.sort(np.log10(np.array([[row[f'i_{split}_rmse'], row[f'j_{split}_rmse']] for row in rows]) + FLOOR), axis=1)
        base = np.column_stack([single_x, layer_x, modality_x])
        features = {'relevance_layer_modality': base}
        features.update({metric: np.column_stack([base, values]) for metric, values in simulation_x.items()})
        for outcome in ('joint', 'interaction'):
            field = f'joint_{split}_rmse' if outcome == 'joint' else f'{split}_interaction_rmse'
            target = np.log10(np.asarray([row[field] for row in rows]) + FLOOR)
            for model, x in features.items():
                model_key = f'{split}:{outcome}:{model}'
                fitted['models'][model_key] = frozen['models'][model_key] if frozen else fit_ridge(x, target)
                for task in task_ids:
                    heldout = tasks == task
                    trained = frozen['models'][model_key] if frozen else fit_ridge(x[~heldout], target[~heldout])
                    predicted = predict_ridge(trained, x[heldout])
                    records.append({'split': split, 'outcome': outcome, 'model': model,
                                    'heldout_task': int(task), 'rows': int(heldout.sum()),
                                    'log10_mse': float(np.mean((predicted - target[heldout]) ** 2))})
    grouped = defaultdict(dict)
    for row in records:
        grouped[row['split'], row['outcome'], row['model']][row['heldout_task']] = row['log10_mse']
    rng = np.random.default_rng(20261009)
    draws = rng.integers(0, len(task_ids), size=(2000, len(task_ids)))
    comparisons = []
    for split in SPLITS:
        for outcome in ('joint', 'interaction'):
            for reference, alternative in [('relevance_layer_modality', metric) for metric in SIMILARITIES] + [('attention_cosine', 'pre_cosine')]:
                differences = np.array([grouped[split, outcome, reference][task] - grouped[split, outcome, alternative][task] for task in task_ids])
                low, high = np.quantile(differences[draws].mean(axis=1), [.025, .975])
                comparisons.append({'split': split, 'outcome': outcome, 'reference': reference,
                                    'alternative': alternative, 'tasks': len(task_ids),
                                    'mean_log10_mse_improvement': float(differences.mean()),
                                    'task_bootstrap_95_low': float(low), 'task_bootstrap_95_high': float(high),
                                    'tasks_improved': int((differences > 0).sum())})
    return records, comparisons, fitted


def matched_differences(rows):
    candidates = {(r['pair_id'], r['state_id']): r for r in rows if r['kind'] == 'candidate'}
    result = []
    for control in rows:
        if control['kind'] != 'matched_random_control':
            continue
        candidate = candidates[control['match_id'], control['state_id']]
        row = {key: candidate[key] for key in ('pair_id', 'state_id', 'task_index', 'layer')}
        row['control_pair_id'] = control['pair_id']
        for split in SPLITS:
            for field in (f'joint_{split}_rmse', f'{split}_interaction_rmse'):
                row[f'{field}_candidate_minus_control'] = candidate[field] - control[field]
        result.append(row)
    assert len(result) == len(candidates)
    return result


def plot_results(rows, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory.mkdir()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    joint = np.array([row['joint_whole_rmse'] for row in rows])
    interaction = np.array([row['whole_interaction_rmse'] for row in rows])
    for ax, metric, label in zip(axes, SIMILARITIES[:2], ('Attention cosine', 'Projected-output cosine')):
        for kind, marker in (('candidate', 'o'), ('matched_random_control', 'x')):
            subset = [r for r in rows if r['kind'] == kind]
            ax.scatter([r[metric] for r in subset], [r['joint_whole_rmse'] + FLOOR for r in subset], s=9, alpha=.25, marker=marker, label=kind)
        ax.set_xlabel(label)
        ax.set_ylabel('Joint whole-chunk RMSE + 1e-5')
        ax.set_yscale('log')
        ax.legend(fontsize=7)
    fig.suptitle('Selected RoboTwin pairs: descriptive association, not proof of redundancy')
    fig.savefig(directory / 'similarity_vs_joint_error.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    largest_single = np.array([max(r['i_whole_rmse'], r['j_whole_rmse']) for r in rows])
    color = [r['pre_cosine'] for r in rows]
    plot = axes[0].scatter(largest_single + FLOOR, joint + FLOOR, c=color, cmap='coolwarm', vmin=-1, vmax=1, s=9, alpha=.4)
    limits = [min((largest_single + FLOOR).min(), (joint + FLOOR).min()), max((largest_single + FLOOR).max(), (joint + FLOOR).max())]
    axes[0].plot(limits, limits, color='black', linewidth=.7)
    axes[0].set_xlabel('Maximum individual RMSE + 1e-5')
    axes[0].set_ylabel('Joint RMSE + 1e-5')
    axes[1].scatter(joint + FLOOR, interaction + FLOOR, c=color, cmap='coolwarm', vmin=-1, vmax=1, s=9, alpha=.4)
    axes[1].set_xlabel('Joint RMSE + 1e-5')
    axes[1].set_ylabel('Non-additive residual J + 1e-5')
    for ax in axes:
        ax.set_xscale('log'); ax.set_yscale('log')
    fig.colorbar(plot, ax=list(axes), label='Projected-output cosine')
    fig.suptitle('Offline whole-chunk errors; J alone does not establish redundancy')
    fig.savefig(directory / 'pairwise_interaction_scatter.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pairs', required=True, type=Path)
    parser.add_argument('--causal-dirs', required=True, nargs='+', type=Path)
    parser.add_argument('--diversity', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--cohort-label', required=True, choices=('development', 'reused_confirmation'))
    parser.add_argument('--development-analysis', type=Path)
    args = parser.parse_args()
    rows, hashes = load_rows(args)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / 'similarity_and_causal.csv', rows)
    write_csv(args.output / 'matched_control_differences.csv', matched_differences(rows))
    frozen = None
    if args.cohort_label != 'development':
        assert args.development_analysis, 'Confirmation requires models frozen on development outcomes'
        model_path = args.development_analysis / 'FROZEN_PREDICTORS.json'
        complete = json.loads((args.development_analysis / 'CAUSAL_ANALYSIS_COMPLETE.json').read_text())
        assert complete['cohort_label'] == 'development' and complete['pair_list_sha256'] == digest(args.pairs)
        assert complete['frozen_predictors_sha256'] == digest(model_path)
        hashes[str(model_path.resolve())] = digest(model_path)
        frozen = json.loads(model_path.read_text())
    predictions, comparisons, fitted = analyze_predictions(rows, frozen)
    model_path = args.output / 'FROZEN_PREDICTORS.json'
    model_path.write_text(json.dumps(fitted, indent=2, allow_nan=False) + '\n')
    write_csv(args.output / 'task_heldout_prediction.csv', predictions)
    write_csv(args.output / 'predictor_comparison.csv', comparisons)
    groups = defaultdict(list)
    for row in rows:
        groups[int(row['task_index']), int(row['layer'])].append(row)
    correlations = []
    for (task, layer), group in sorted(groups.items()):
        for metric in SIMILARITIES:
            for outcome in ('joint_whole_rmse', 'whole_interaction_rmse'):
                correlations.append({'task_index': task, 'layer': layer, 'similarity': metric,
                                     'outcome': outcome, 'rows': len(group),
                                     'spearman': spearman([r[metric] for r in group], [r[outcome] for r in group])})
    write_csv(args.output / 'task_layer_correlations.csv', correlations)
    plot_results(rows, args.output / 'plots')
    (args.output / 'CAUSAL_ANALYSIS_COMPLETE.json').write_text(json.dumps({
        'cohort_label': args.cohort_label, 'rows': len(rows),
        'states': sorted({int(row['state_id']) for row in rows}),
        'input_hashes': hashes, 'pair_list_sha256': digest(args.pairs),
        'frozen_predictors_sha256': digest(model_path),
        'prediction_protocol': 'Fixed ridge alpha=1, train-only standardization; leave-one-task-out for development, fully frozen development models for confirmation. Predict log10(error+1e-5) from single-edge errors, layer, modality, optionally one similarity.',
        'uncertainty': '2000 paired task bootstrap draws of per-task MSE differences; conditional on fixed selected pairs, not independent pair samples or a fresh-task test.',
        'limitations': 'All 108 archived states appeared in prior work. Predictive association and interaction residual do not alone demonstrate causal redundancy or closed-loop success.',
        'pruning_gate_decided': False,
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
