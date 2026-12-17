"""Analyze paired preferred/nonpreferred edge removal without declaring success."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


EPS = 1e-6
KEYS = ['candidate_group', 'candidate_layer', 'candidate_head']


def analyze(profile, causal):
    profile_complete = json.loads((profile / 'PROFILE_COMPLETE.json').read_text())
    causal_complete = json.loads((causal / 'CAUSAL_COMPLETE.json').read_text())
    assert profile_complete['state_ids'] == causal_complete['state_ids']
    assert len(causal_complete['state_ids']) == 108
    full = pd.read_csv(causal / 'full_denoise_intervention.csv')
    single = pd.read_csv(causal / 'single_forward_intervention.csv')
    sham = pd.read_csv(causal / 'sham_calibration.csv')
    assert len(full) == causal_complete['full_rows']
    assert len(single) == causal_complete['single_rows']
    assert len(sham) == causal_complete['sham_rows']
    assert not full[['state_id', *KEYS, 'test_kind', 'removed_modality']].duplicated().any()
    assert not single[['state_id', *KEYS, 'test_kind', 'removed_modality', 'denoise_step']].duplicated().any()
    assert not sham[['state_id', *KEYS, 'test_kind', 'denoise_step']].duplicated().any()
    sham_summary = sham.groupby(KEYS + ['test_kind'], sort=True).agg(
        states=('state_id', 'nunique'), sham_rmse_mean=('rmse', 'mean'),
        sham_rmse_max=('rmse', 'max'), sham_relative_l2_max=('relative_l2', 'max'),
    ).reset_index()
    assert sham_summary.states.eq(108).all()
    sham_summary.to_csv(causal / 'sham_calibration_summary.csv', index=False)
    sham_max_rmse = float(sham.rmse.max())
    candidates = full[(full.test_kind == 'candidate') & (full.candidate_group != 'mixed')]
    if candidates.empty:
        pd.DataFrame(columns=['candidate_group', 'layer', 'head', 'causal_specificity',
                              'log_causal_specificity']).to_csv(
                                  causal / 'causal_specificity_summary.csv', index=False)
        pd.DataFrame(columns=['candidate_group', 'layer', 'head', 'removed_modality',
                              'candidate_rmse_mean', 'random_rmse_mean']).to_csv(
                                  causal / 'random_matched_summary.csv', index=False)
        pd.DataFrame(columns=KEYS + ['edge_role', 'denoise_step', 'rmse', 'cosine',
                                     'l2', 'relative_l2']).to_csv(
                                         causal / 'single_forward_summary.csv', index=False)
        plots = causal / 'plots'; plots.mkdir(exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.set(xlabel='absolute median specialization |S|',
               ylabel='log causal specificity log C',
               title='No signed specialized heads were found')
        fig.tight_layout(); fig.savefig(
            plots / 'specialization_vs_causal_specificity.png', dpi=160)
        plt.close(fig)
        result = dict(states=108, strong_heads=0, eps=EPS, sham_max_rmse=sham_max_rmse,
                      spearman_rho=None,
                      spearman_pvalue=None, heads_with_log_causal_ci_above_zero=0,
                      report_status='No signed strong-head group; causal specificity is undefined.')
        (causal / 'causal_analysis.json').write_text(
            json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(json.dumps(result, allow_nan=False), flush=True)
        return
    pivot = candidates.pivot(index=['state_id', 'task_index', *KEYS],
                             columns='edge_role', values='whole_rmse').reset_index()
    assert {'preferred', 'nonpreferred'} <= set(pivot.columns)
    pivot['paired_difference'] = pivot['preferred'] - pivot['nonpreferred']
    pivot['paired_ratio'] = (pivot['preferred'] + EPS) / (pivot['nonpreferred'] + EPS)
    rows = []
    for group_key, frame in pivot.groupby(KEYS, sort=True):
        group, layer, head = group_key
        assert len(frame) == 108 and frame.task_index.nunique() == 12
        pref = float(frame.preferred.mean()); nonpref = float(frame.nonpreferred.mean())
        row = dict(candidate_group=group, layer=layer, head=head,
                   states=len(frame), preferred_rmse_mean=pref,
                   nonpreferred_rmse_mean=nonpref,
                   causal_specificity=(pref + EPS) / (nonpref + EPS),
                   log_causal_specificity=float(np.log((pref + EPS) / (nonpref + EPS))),
                   paired_difference_median=float(frame.paired_difference.median()),
                   paired_fraction_pref_worse=float((frame.paired_difference > 0).mean()))
        # Cluster bootstrap by task, so repeated states from one task are not
        # treated as independent task-level evidence.
        task_means = frame.groupby('task_index')[['preferred', 'nonpreferred']].mean().to_numpy()
        rng = np.random.default_rng(20260929 + int(layer) * 24 + int(head))
        picks = rng.integers(0, len(task_means), size=(5000, len(task_means)))
        sampled = task_means[picks].mean(axis=1)
        log_ratio = np.log((sampled[:, 0] + EPS) / (sampled[:, 1] + EPS))
        row['log_causal_ci_low'], row['log_causal_ci_high'] = map(
            float, np.percentile(log_ratio, [2.5, 97.5]))
        rows.append(row)
    summary = pd.DataFrame(rows)
    specialization = pd.read_csv(profile / 'head_profile_summary.csv')
    summary = summary.merge(specialization[['layer', 'head', 'specialization_median',
        'sign_consistency', 'task_sign_consistency', 'step_sign_consistency']],
        on=['layer', 'head'], validate='one_to_one')
    summary.to_csv(causal / 'causal_specificity_summary.csv', index=False)
    rho, pvalue = spearmanr(summary.specialization_median.abs(), summary.log_causal_specificity)
    rho_value = float(rho) if np.isfinite(rho) else None
    pvalue_value = float(pvalue) if np.isfinite(pvalue) else None
    random_rows = []
    for key, frame in full.groupby(KEYS + ['removed_modality'], sort=True):
        candidate = frame[frame.test_kind == 'candidate'].sort_values('state_id')
        random = frame[frame.test_kind == 'random_matched'].sort_values('state_id')
        assert len(candidate) == len(random) == 108
        assert np.array_equal(candidate.state_id.to_numpy(), random.state_id.to_numpy())
        random_rows.append(dict(candidate_group=key[0], layer=key[1], head=key[2],
            removed_modality=key[3], candidate_rmse_mean=float(candidate.whole_rmse.mean()),
            random_rmse_mean=float(random.whole_rmse.mean()),
            candidate_better_fraction=float((candidate.whole_rmse.to_numpy()
                                             < random.whole_rmse.to_numpy()).mean())))
    pd.DataFrame(random_rows).to_csv(causal / 'random_matched_summary.csv', index=False)
    velocity = single[(single.test_kind == 'candidate') & (single.candidate_group != 'mixed')]
    velocity_summary = velocity.groupby(KEYS + ['edge_role', 'denoise_step'], sort=True)[
        ['rmse', 'cosine', 'l2', 'relative_l2']].mean().reset_index()
    velocity_summary.to_csv(causal / 'single_forward_summary.csv', index=False)

    plots = causal / 'plots'; plots.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    for group, color in [('video', 'tab:blue'), ('action', 'tab:orange')]:
        points = summary[summary.candidate_group == group]
        ax.scatter(points.specialization_median.abs(), points.log_causal_specificity,
                   label=group, color=color, s=50)
        for _, item in points.iterrows():
            ax.annotate(f"L{int(item['layer'])}H{int(item['head'])}",
                        (abs(item.specialization_median), item.log_causal_specificity),
                        xytext=(3, 3), textcoords='offset points', fontsize=7)
    ax.axhline(0, color='gray', lw=1)
    ax.set(xlabel='absolute median specialization |S|', ylabel='log causal specificity log C',
           title=f'RoboTwin head preference vs causality (Spearman ρ={rho_value if rho_value is not None else "undefined"})')
    ax.legend(); fig.tight_layout()
    fig.savefig(plots / 'specialization_vs_causal_specificity.png', dpi=160)
    plt.close(fig)
    result = dict(states=108, strong_heads=len(summary), eps=EPS,
                  sham_max_rmse=sham_max_rmse,
                  spearman_rho=rho_value, spearman_pvalue=pvalue_value,
                  heads_with_log_causal_ci_above_zero=int((summary.log_causal_ci_low > 0).sum()),
                  report_status='No conclusion assigned; inspect effect sizes, task variation, and random controls.')
    (causal / 'causal_analysis.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile-output', type=Path, required=True)
    parser.add_argument('--causal-output', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.profile_output, args.causal_output)
