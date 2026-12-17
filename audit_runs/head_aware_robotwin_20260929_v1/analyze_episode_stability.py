"""Derive episode-level preference stability from the complete frozen profile."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def analyze(profile: Path, output: Path) -> None:
    complete = json.loads((profile / 'PROFILE_COMPLETE.json').read_text())
    assert complete['state_ids'] == list(range(108))
    data = pd.read_csv(profile / 'head_profile_per_state.csv', usecols=[
        'state_id', 'task_index', 'episode_index', 'rollout_phase',
        'denoise_step', 'layer', 'head', 'specialization'])
    assert len(data) == complete['expected_rows'] == 777600
    assert not data[['state_id', 'denoise_step', 'layer', 'head']].duplicated().any()
    cohort = data[['state_id', 'task_index', 'episode_index', 'rollout_phase']].drop_duplicates()
    assert len(cohort) == 108 and cohort.task_index.nunique() == 12
    assert cohort.groupby(['task_index', 'episode_index']).size().eq(3).all()
    assert cohort.groupby(['task_index', 'episode_index'])['rollout_phase'].agg(
        lambda x: set(x) == {'early', 'middle', 'late'}).all()

    keys = ['task_index', 'episode_index', 'layer', 'head']
    episode = data.groupby(keys, sort=True).agg(
        n=('specialization', 'size'),
        specialization_mean=('specialization', 'mean'),
        specialization_median=('specialization', 'median'),
        specialization_std=('specialization', 'std'),
        fraction_video_preferring=('specialization', lambda x: (x > 0).mean()),
        fraction_action_preferring=('specialization', lambda x: (x < 0).mean()),
    ).reset_index()
    assert len(episode) == 36 * 30 * 24 and episode.n.eq(30).all()
    summary = pd.read_csv(profile / 'head_profile_summary.csv', usecols=[
        'layer', 'head', 'specialization_median'])
    episode = episode.merge(summary.rename(columns={
        'specialization_median': 'global_specialization_median'}),
        on=['layer', 'head'], validate='many_to_one')
    episode['sign_matches_global'] = (
        np.sign(episode.specialization_mean) ==
        np.sign(episode.global_specialization_median))
    episode.to_csv(output / 'head_stability_by_episode.csv', index=False)
    head = episode.groupby(['layer', 'head'], sort=True).agg(
        episodes=('episode_index', 'size'),
        episode_sign_consistency=('sign_matches_global', 'mean'),
        episode_mean_std=('specialization_mean', 'std'),
    ).reset_index()
    assert len(head) == 30 * 24 and head.episodes.eq(36).all()
    head.to_csv(output / 'head_episode_consistency_summary.csv', index=False)
    (output / 'EPISODE_ANALYSIS_COMPLETE.json').write_text(json.dumps({
        'episodes': 36, 'heads': 720, 'rows': len(episode),
        'profile_complete_sha256': hashlib.sha256(
            (profile / 'PROFILE_COMPLETE.json').read_bytes()).hexdigest(),
    }, indent=2) + '\n')
    print(json.dumps({'episodes': 36, 'heads': 720, 'rows': len(episode)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('profile_output', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    analyze(args.profile_output.resolve(), args.output.resolve())
