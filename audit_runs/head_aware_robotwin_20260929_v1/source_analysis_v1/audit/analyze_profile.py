"""Aggregate RoboTwin head specialization and select empirical causal probes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def aggregate(group):
    s = group['specialization'].to_numpy(dtype=np.float64)
    return pd.Series({
        'n': len(s), 'specialization_mean': float(np.mean(s)),
        'specialization_median': float(np.median(s)),
        'specialization_std': float(np.std(s)),
        'specialization_p10': float(np.percentile(s, 10)),
        'specialization_p90': float(np.percentile(s, 90)),
        'video_mass_mean': float(group['video_mass'].mean()),
        'action_mass_mean': float(group['action_mass'].mean()),
        'entropy_mean': float(group['entropy'].mean()),
    })


def analyze(root):
    complete = json.loads((root / 'PROFILE_COMPLETE.json').read_text())
    assert len(complete['state_ids']) == 108, 'Need all 108 frozen states before head selection'
    data = pd.read_csv(root / 'head_profile_per_state.csv')
    assert len(data) == complete['expected_rows']
    assert data[['state_id', 'denoise_step', 'layer', 'head']].duplicated().sum() == 0
    keys = ['layer', 'head']
    summary = data.groupby(keys, sort=True).apply(aggregate, include_groups=False).reset_index()
    signs = np.sign(data['specialization'].to_numpy())
    data = data.assign(sign=signs)
    consistency = data.groupby(keys)['sign'].agg(lambda x: max((x > 0).mean(), (x < 0).mean()))
    summary['sign_consistency'] = consistency.to_numpy()
    summary['fraction_video_preferring'] = data.groupby(keys)['sign'].agg(lambda x: (x > 0).mean()).to_numpy()
    summary['fraction_action_preferring'] = data.groupby(keys)['sign'].agg(lambda x: (x < 0).mean()).to_numpy()
    by_task = data.groupby(['task_index', 'task_block', *keys], sort=True).apply(
        aggregate, include_groups=False).reset_index()
    by_step = data.groupby(['denoise_step', *keys], sort=True).apply(
        aggregate, include_groups=False).reset_index()
    by_phase = data.groupby(['rollout_phase', *keys], sort=True).apply(
        aggregate, include_groups=False).reset_index()
    task_means = by_task.pivot(index=keys, columns='task_index', values='specialization_mean')
    global_sign = np.sign(summary['specialization_median'].to_numpy())
    summary['task_sign_consistency'] = np.mean(
        np.sign(task_means.to_numpy()) == global_sign[:, None], axis=1)
    step_means = by_step.pivot(index=keys, columns='denoise_step', values='specialization_mean')
    summary['step_sign_consistency'] = np.mean(
        np.sign(step_means.to_numpy()) == global_sign[:, None], axis=1)
    summary.to_csv(root / 'head_profile_summary.csv', index=False)
    by_task.to_csv(root / 'head_stability_by_task.csv', index=False)
    by_step.to_csv(root / 'head_stability_by_denoise_step.csv', index=False)
    by_phase.to_csv(root / 'head_stability_by_rollout_phase.csv', index=False)

    # Rank only after observing the full empirical distribution. Strong heads
    # need large specialization and consistency; mixed heads need S near zero.
    summary['rank_strength'] = (summary['specialization_median'].abs()
        * summary['sign_consistency'] * summary['task_sign_consistency']
        * summary['step_sign_consistency'])
    video = summary[summary['specialization_median'] > 0].nlargest(5, 'rank_strength')
    action = summary[summary['specialization_median'] < 0].nlargest(5, 'rank_strength')
    selected = {(int(row['layer']), int(row['head'])) for frame in (video, action)
                for _, row in frame.iterrows()}
    mixed_pool = summary[[ (int(row['layer']), int(row['head'])) not in selected
        for _, row in summary.iterrows() ]]
    mixed = mixed_pool.assign(mixed_rank=mixed_pool['specialization_median'].abs()
                           + 0.1 * mixed_pool['specialization_std']).nsmallest(5, 'mixed_rank')
    assert len(mixed) == 5
    def records(frame):
        return [{k: float(row[k]) if k not in ('layer', 'head') else int(row[k])
                 for k in ('layer', 'head', 'specialization_median', 'specialization_std',
                           'sign_consistency', 'task_sign_consistency',
                           'step_sign_consistency')}
                for _, row in frame.iterrows()]
    for name, frame in [('video', video), ('action', action), ('mixed', mixed)]:
        (root / f'candidate_{name}_heads.json').write_text(
            json.dumps({'selection': name, 'heads': records(frame)}, indent=2) + '\n')

    plots = root / 'plots'
    plots.mkdir(exist_ok=True)
    heat = summary.pivot(index='layer', columns='head', values='specialization_median')
    fig, ax = plt.subplots(figsize=(12, 9))
    im = ax.imshow(heat.to_numpy(), aspect='auto', cmap='coolwarm',
                   vmin=-np.max(np.abs(heat.to_numpy())),
                   vmax=np.max(np.abs(heat.to_numpy())))
    ax.set(xlabel='head', ylabel='layer', title='RoboTwin median log video/action density')
    fig.colorbar(im, ax=ax, label='specialization S')
    fig.tight_layout(); fig.savefig(plots / 'specialization_heatmap.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(summary['specialization_median'], bins=40)
    ax.set(xlabel='median S per head', ylabel='heads', title='RoboTwin head specialization')
    fig.tight_layout(); fig.savefig(plots / 'specialization_distribution.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, frame in [('video', video), ('action', action), ('mixed', mixed)]:
        for _, row in frame.iterrows():
            seq = by_step[(by_step.layer == row['layer']) & (by_step['head'] == row['head'])]
            ax.plot(seq.denoise_step, seq.specialization_median, label=f"{name} L{int(row['layer'])}H{int(row['head'])}")
    ax.set(xlabel='denoise step', ylabel='median S', title='Selected heads across denoising')
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout(); fig.savefig(plots / 'specialization_by_step.png', dpi=160); plt.close(fig)
    print(json.dumps({'heads': len(summary), 'rows': len(data),
                      'candidate_counts': {'video': len(video), 'action': len(action),
                                           'mixed': len(mixed)},
                      'specialization_range': [float(summary.specialization_median.min()),
                                               float(summary.specialization_median.max())],
                      'candidates': {'video': records(video), 'action': records(action),
                                     'mixed': records(mixed)}}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('profile_output', type=Path)
    args = parser.parse_args()
    analyze(args.profile_output)
