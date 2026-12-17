"""Descriptive Phase A plots and leave-one-task-out similarity stability; SCO CPU only."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_diversity import LAYERS, METRICS


def ranks(values):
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


def correlation(left, right, ranked=False):
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    valid = np.isfinite(left) & np.isfinite(right)
    left, right = left[valid], right[valid]
    if len(left) < 3:
        return None
    if ranked:
        left, right = ranks(left), ranks(right)
    if np.ptp(left) == 0 or np.ptp(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--analysis', required=True, type=Path)
    parser.add_argument('--plots', required=True, type=Path)
    args = parser.parse_args()
    complete = json.loads((args.analysis / 'DIVERSITY_ANALYSIS_COMPLETE.json').read_text())
    assert complete['states'] == 36 and tuple(complete['layers']) == LAYERS
    summaries = {}
    for name in ('attention_similarity.csv', 'projected_output_similarity.csv'):
        with (args.analysis / name).open(newline='') as stream:
            for row in csv.DictReader(stream):
                key = row['metric'], int(row['layer']), int(row['head_i']), int(row['head_j'])
                assert key not in summaries
                summaries[key] = float(row['mean_cosine'])
    assert len(summaries) == len(LAYERS) * 276 * len(METRICS)
    args.plots.mkdir(parents=True, exist_ok=False)
    pair_order = [(i, j) for i in range(24) for j in range(i + 1, 24)]
    for metric, filename, label in (
        ('pre_cosine', 'head_similarity_heatmap.png', 'Projected head output'),
        ('attention_cosine', 'attention_similarity_heatmap.png', 'Attention pattern'),
        ('gated_cosine', 'gated_output_similarity_heatmap.png', 'Gated projected output'),
    ):
        fig, axes = plt.subplots(4, 3, figsize=(11, 13), constrained_layout=True)
        for ax, layer in zip(axes.flat, LAYERS):
            matrix = np.full((24, 24), np.nan)
            for i, j in pair_order:
                matrix[i, j] = matrix[j, i] = summaries[metric, layer, i, j]
            plot = ax.imshow(matrix, cmap='coolwarm', vmin=-1, vmax=1)
            ax.set_title(f'Layer {layer}')
            ax.set_xticks([0, 6, 12, 18, 23])
            ax.set_yticks([0, 6, 12, 18, 23])
            ax.set_xlabel('Head'); ax.set_ylabel('Head')
        fig.colorbar(plot, ax=list(axes.flat), shrink=.7, label='Mean same-query cosine')
        fig.suptitle(f'{label}: RoboTwin, 36 development states\nObservational similarity; diagonal omitted')
        fig.savefig(args.plots / filename, dpi=180)
        plt.close(fig)
    comparisons = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, metric, label in zip(axes, ('pre_cosine', 'gated_cosine'), ('Projected output', 'Gated output')):
        for li, layer in enumerate(LAYERS):
            x = [summaries['attention_cosine', layer, i, j] for i, j in pair_order]
            y = [summaries[metric, layer, i, j] for i, j in pair_order]
            ax.scatter(x, y, s=9, alpha=.4, color=plt.get_cmap('tab20')(li), label=str(layer))
            comparisons.append({'metric': metric, 'layer': layer, 'pairs': 276,
                                'pearson': correlation(x, y), 'spearman': correlation(x, y, True)})
        ax.set_xlabel('Attention-pattern cosine'); ax.set_ylabel(f'{label} cosine')
        ax.set_title(label); ax.grid(alpha=.15)
    axes[1].legend(title='Layer', ncol=2, fontsize=8, loc='upper right')
    fig.suptitle('RoboTwin development: attention vs. output similarity\nEach point is a same-layer head pair; no causal inference')
    fig.savefig(args.plots / 'attention_vs_output_similarity.png', dpi=180)
    plt.close(fig)
    task_cells = defaultdict(list)
    observed_states = set()
    with (args.analysis / 'per_state_pair_similarity.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            observed_states.add(int(row['state_id']))
            value = float(row['mean_cosine'])
            if np.isfinite(value):
                task_cells[row['metric'], int(row['layer']), int(row['task_index']),
                           int(row['head_i']), int(row['head_j'])].append(value)
    assert observed_states == set(complete['state_ids'])
    tasks = sorted({key[2] for key in task_cells})
    assert len(tasks) == 12
    task_means = {key: float(np.mean(values)) for key, values in task_cells.items()}
    stability = []
    for metric in METRICS:
        for layer in LAYERS:
            for task in tasks:
                own, rest = [], []
                for i, j in pair_order:
                    own.append(task_means.get((metric, layer, task, i, j), np.nan))
                    other = [task_means[metric, layer, t, i, j] for t in tasks if t != task
                             and (metric, layer, t, i, j) in task_means]
                    rest.append(float(np.mean(other)) if len(other) == len(tasks) - 1 else np.nan)
                valid = np.isfinite(own) & np.isfinite(rest)
                stability.append({'metric': metric, 'layer': layer, 'task_index': task,
                                  'valid_pairs': int(valid.sum()),
                                  'heldout_task_vs_other_tasks_spearman': correlation(own, rest, True)})
    with (args.analysis / 'similarity_stability.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(stability[0])); writer.writeheader(); writer.writerows(stability)
    (args.analysis / 'PHASE_A_DESCRIPTIVE_SUMMARY.json').write_text(json.dumps({
        'states': 36, 'tasks': 12, 'layers': list(LAYERS),
        'attention_vs_output_by_layer': comparisons,
        'stability_definition': 'Rank of 276 same-layer pair cosines in each task versus mean in the other 11 tasks; descriptive development stability, not unbiased confirmation.',
        'causal_redundancy_tested': False,
        'plots': sorted(path.name for path in args.plots.glob('*.png')),
    }, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
