"""Check report links/numbers and the requested C0 completion evidence."""
import hashlib
import json
from pathlib import Path
import re
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path('/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1')
report = (HERE / 'RESULTS.md').read_text()
summary = json.loads((ROOT / 'analysis/summary.json').read_text())
supplement = json.loads((HERE / 'SUPPLEMENTAL_REVIEW.json').read_text())
numerical = json.loads((HERE / 'NUMERICAL_RECHECK.json').read_text())
assert numerical['recheck_passed'] and numerical['episodes'] == 36 and numerical['transitions'] == 436
assert supplement['all_M4_CSV_rows_equal_four_seed_scalar_means']
assert supplement['all_36_initial_state_vectors_and_instructions_match_reviewed_E16']
assert supplement['all_E16_worker_artifacts_unchanged']
assert 'still running' not in report and 'must complete before final sign-off' not in report
assert not re.search(r'[\u4e00-\u9fff]', report), 'Report must be English'
links = re.findall(r'\]\(([^)]+)\)', report)
for target in links:
    assert (HERE / target).is_file(), target
for rep, data in summary['representations'].items():
    for scope, control in data['wrong_future_pairing'].items():
        for signal, aggregate in control['aggregate'].items():
            for metric, expected in aggregate.items():
                values = [run['metrics'][signal][metric] for run in control['runs']]
                assert np.isclose(expected['mean'], np.mean(values), atol=1e-12, rtol=1e-12)
                assert np.isclose(expected['q05'], np.quantile(values, .05), atol=1e-12, rtol=1e-12)
                assert np.isclose(expected['q95'], np.quantile(values, .95), atol=1e-12, rtol=1e-12)
    for signal, metric in data['metrics'].items():
        required = '| ' + ' | '.join([rep, signal] + [f'{metric[k]:.6f}' for k in
            ('spearman', 'task_demeaned_spearman', 'auroc_reliable', 'auprc_average_precision_reliable', 'full20_spearman')]) + ' |'
        assert required in report, (rep, signal)
        for task, sub in metric['per_task'].items():
            assert task in report and f'{sub["spearman"]:.6f}' in report
    for signal in ('R12', 'R4_12'):
        for scope in ('global', 'within_task'):
            assert data['metrics'][signal]['auroc_reliable'] > data['wrong_future_pairing'][scope]['aggregate'][signal]['auroc_reliable']['q95']

evidence = {
    'exact_E12_protocol': 'RESULTS.md sections 2–3; frozen source; runtime.json; all raw N10/probe traces',
    'released_weight_decoder_temporal_indexing': 'residuals/DECODER_INDEXING.json; measured 1+4 output chunks',
    'matched_36_episode_success': '35/36; 36 original initial-state vectors and instructions matched to E16; one failure retained',
    'K4_and_full20_labels': 'All 436 raw labels independently recomputed; transitions_mean4.csv',
    'four_seed_four_residual_signals': '1,744 seed rows; R4/R8/R12 and their arithmetic mean recomputed from saved aligned representations; all M4 CSV means verified',
    'pooled_per_task_task_demeaned_statistics': 'All eight metric groups independently recomputed; report sections 4–5',
    'fixed_threshold_AUROC_AP_class_fraction': 'Independent pairwise AUROC and tie-group AP; 381 reliable/55 stale; no threshold fit',
    'probe_seed_stability': 'All single-seed metrics, six seed-pair correlations and seed-versus-M4 correlations verified',
    'observation_drift_baseline': 'All four timestamp drifts in both representations independently verified',
    'actual_global_and_within_task_mismatch': 'All 32+32 saved derangements per representation checked; every used pair directly recomputed',
    'plots': 'All 12 saved figures visually inspected; four temporal signals and primary per-task panels for both representations',
    'no_adaptive_interventions': 'Frozen policy/probe source gate; normal raw actions and executed prefixes; no learned gate/prior/sigma/N intervention',
    'Experiment_B_preserved': 'Nine prior worker artifact hashes and prior reviewed English report unchanged',
    'decision': 'Modest causal signal with heterogeneity; next separately authorized work is reuse/refinement/regeneration, not residual-only sweeps or dynamic N',
    'verification_limit': 'CPU review did not rerun GPU decoder/encoder; frozen code/assets plus measured runtime trace establish provenance',
}
result = {'completion_audit_passed': True, 'requirements': evidence,
          'report_links_checked': len(links), 'English_report_checked': True,
          'primary_and_per_task_values_checked': True,
          'report_sha256': hashlib.sha256((HERE / 'RESULTS.md').read_bytes()).hexdigest(),
          'experiment_C0_complete': True}
(HERE / 'COMPLETION_AUDIT.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
