"""Finalize only after the full-layer numerical and requirement audit passes."""
from pathlib import Path
import re
import numpy as np
from io_utils import read,save,sha
from load_data import load_data,RAW

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def main():
    data=load_data()
    feature=read(HERE/'FEATURE_REVIEW.json')
    statistics=read(HERE/'STATISTICAL_REVIEW.json')
    assert feature['passed'] and feature['states']==772 and feature['layers']==30
    assert feature['primary_features_per_layer']==6 and feature['action_nfe']==0
    for name in ('all_raw_tensor_hashes_verified','independent_pairwise_and_eigenvalue_formulas',
                 'archived_l19_reused','controls_independently_recomputed'):
        assert feature[name]
    assert statistics['passed'] and statistics['primary_nested_candidates']==180
    for name in ('all_fixed_oof_predictions_checked','all_28_nested_scores_checked_by_augmented_lstsq',
        'all_associations_checked','all_metrics_and_bin_diagnostics_checked','all_csv_tables_checked','outer_tasks_excluded'):
        assert statistics[name]
    assert feature['reviewer_sha256']==statistics['reviewer_sha256']==sha(HERE/'review_layers.py')
    assert feature['features_sha256']==sha(RAW/'FEATURES.npz')
    assert feature['raw_complete_sha256']==sha(RAW/'FEATURES_COMPLETE.json')
    for name,digest in statistics['artifacts'].items():
        assert sha(HERE/'analysis_v1'/name)==digest
    tests=read(HERE/'CPU_TESTS.json')
    assert tests['passed'] and all(r['returncode']==0 for r in tests['runs'])
    for path,digest in tests['source_files'].items():
        assert sha(path)==digest,path
    assert sum(int(re.search(r'Ran (\d+) tests',r['stderr']).group(1)) for r in tests['runs'])==21
    job=read(HERE/'JOB_COMPLETE.json')
    assert job['state']=='SUCCEEDED' and job['name']=='pt-z6sigu7w'
    assert job['lme']['current_retries']==0
    prior=ROOT.parent/'prior_guided_compute_20260927_v1'
    prior_review=read(prior/'REVIEW_COMPLETE.json')
    assert prior_review['goal_requirements_complete']
    for name,digest in prior_review['artifacts'].items():
        assert sha(prior/name)==digest,name
    oracle=read(prior/'verified_analysis_v1/SUMMARY.json')
    primary,=[r for r in oracle['thresholds'] if r['delta']==.01]
    np.testing.assert_array_equal(data['y'],primary['nstar'])
    summary=read(HERE/'analysis_v1/SUMMARY.json')
    assert summary['strongest_fixed_candidate_exploratory']=='l28/V/token_dispersion'
    assert summary['nested_macro_mae_improvement']<0
    assert summary['nested_improved_tasks']==13 and summary['nested_worsened_tasks']==15
    report=(ROOT/'RESULTS.md').read_text()
    assert 'independent reviews still running' not in report
    assert 'WEAK' in report and 'NO' in report
    for i,label in enumerate(('s only','Selected c only','s + selected c')):
        row=summary['nested'][('s_only','c_only','s_plus_c')[i]]
        expected='| '+label+' | '+' | '.join(f'{row[n]:.4f}'.replace('-','−') for n in
            ('macro_task_mae','mae','rmse','r2'))+' |'
        assert expected in report,expected
    for row in summary['within_s_bins']:
        r,b,c=row['raw'],row['s_only_residual'],row['nested_s_plus_c_residual']
        expected=(f"| {row['bin']} | {r['states']} | {r['variance']:.3f} | {r['task_mean_spread']:.3f} | "
            f"{b['variance']:.3f} → {c['variance']:.3f} | "
            f"{b['task_mean_spread']:.3f} → {c['task_mean_spread']:.3f} |")
        assert expected in report,expected
    for target in re.findall(r'\]\(([^)]+)\)',report):
        assert (ROOT/target).exists(),target
    final=dict(summary,verdict='WEAK',incremental_information='NO',
        decision_scope='No robust incremental value demonstrated by the nested task-held-out search; not proof of universal absence',
        feature_review_sha256=sha(HERE/'FEATURE_REVIEW.json'),
        statistical_review_sha256=sha(HERE/'STATISTICAL_REVIEW.json'),
        report_sha256=sha(ROOT/'RESULTS.md'),complete=True)
    save(ROOT/'FINAL_SUMMARY.json',final)
    evidence={
        'same_772_states_28_tasks_and_original_s_labels':['all_layers/frozen_v1/INPUTS.json','all_layers/load_data.py','all_layers/FEATURE_REVIEW.json'],
        'zero_action_nfe_pre_action_availability':['all_layers/frozen_v1/source_v1/src/fastwam/models/wan22/fastwam.py',
            'all_layers/frozen_v1/collect.py','all_layers/CPU_TESTS.json','all_layers/FEATURE_REVIEW.json'],
        'all_30_layers_six_training_free_statistics':['all_layers/frozen_v1/PROTOCOL.md','all_layers/FEATURE_REVIEW.json'],
        'all_candidate_correlations_and_per_task_signs':['all_layers/analysis_v1/candidate_summary.csv','all_layers/analysis_v1/per_task_correlations.csv','all_layers/STATISTICAL_REVIEW.json'],
        's_c_sc_task_heldout_and_inner_selection':['all_layers/analysis_v1/FOLDS.json','all_layers/analysis_v1/OOF.npz','all_layers/STATISTICAL_REVIEW.json'],
        'within_s_variance_spread_and_compute_separation':['all_layers/analysis_v1/within_s_bins.csv','all_layers/analysis_v1/descriptive_2d.csv','RESULTS.md'],
        'old_tail_controls_not_primary':['all_layers/frozen_v1/PROTOCOL.md','all_layers/analysis_v1/candidate_summary.csv'],
        'english_report_strongest_signal_and_verdicts':['RESULTS.md','FINAL_SUMMARY.json'],
        'no_environment_action_sweep_or_final_allocator':['all_layers/frozen_v1/collect.py','all_layers/analyze_layers.py','all_layers/FEATURE_REVIEW.json']}
    paths={p for values in evidence.values() for p in values}
    paths.update(['COMPLETION_CHECKLIST.md','STATUS.md','all_layers/JOB_COMPLETE.json','all_layers/SUBMISSION_VERIFIED.json'])
    save(ROOT/'REVIEW_COMPLETE.json',dict(goal_requirements_complete=True,states=772,tasks=28,
        layers=30,primary_candidates=180,controls=2,action_nfe=0,environment_steps=0,
        verdict='WEAK',incremental_information='NO',evidence_by_requirement=evidence,
        artifacts={p:sha(ROOT/p) for p in sorted(paths)},
        raw_complete_sha256=sha(RAW/'FEATURES_COMPLETE.json'),finalizer_sha256=sha(__file__)))
    print('FULL_PRE_ACTION_AUDIT_REVIEW_COMPLETE',flush=True)


if __name__=='__main__':
    main()
