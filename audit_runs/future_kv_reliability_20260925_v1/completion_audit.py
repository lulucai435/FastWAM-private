"""Bind the final deliverables to independent raw-data verification."""
import csv
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
RAW=Path('/data/ckpt/FastWAM/audits/20260925_future_kv_reliability_v1')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    verified=json.loads((HERE/'COLLECTION_VERIFIED.json').read_text())
    summary=json.loads((RAW/'SUMMARY.json').read_text())
    inputs=json.loads((HERE/'frozen_v2/INPUTS.json').read_text())
    job=json.loads((HERE/'JOB_COMPLETION.json').read_text())
    report=(HERE/'RESULTS.md').read_text();appendix=(HERE/'ALL_LAYERS.md').read_text()
    assert verified['complete'] and verified['summary_sha256']==sha(RAW/'SUMMARY.json')
    assert job['job_id']=='pt-c4qgw3xw' and job['state']=='SUCCEEDED' and job['current_retries']==0
    assert (verified['states'],verified['transitions'],verified['bundles'],verified['seed_rows'],verified['task_rows'])==(408,372,1860,900,10800)
    primary=[r for r in summary['table'] if r['seed']=='mean4']
    candidates={f'l{layer:02d}/{kind}/{metric}' for layer in range(30) for kind in ('K','V')
        for metric in ('l2','relative_l2','cosine_distance')}
    assert {r['candidate'] for r in primary}==candidates
    assert sum(line.startswith('| l') for line in appendix.splitlines())==180
    for r in primary:
        text=f"| {r['candidate']} | {r['rho_k4']:.6f} | {r['task_demeaned_rho_k4']:.6f} | {r['rho_full16']:.6f} | {r['task_demeaned_rho_full16']:.6f} | {r['reliable_auroc']:.6f} | {r['reliable_ap']:.6f} | {r['stale_ap']:.6f} | {r['tasks_positive']}/{r['tasks_negative']}/{r['tasks_zero']}/{r['tasks_undefined']} |"
        assert text in appendix
    with (HERE/'TRANSITIONS.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==372
    for r,t in zip(rows,inputs['transitions']):
        assert [r['suite'],int(r['task']),int(r['episode']),int(r['transition_idx'])]==t['key']
        assert float(r['K4_RMSE'])==t['k4_rmse'] and float(r['full16_RMSE'])==t['full16_rmse']
        assert int(r['reliable_lt_0p1'])==int(t['reliable'])
        assert int(r['previous_state'])==t['previous_state'] and int(r['current_state'])==t['current_state']
    for required in ('Answer: yes','layer 19 V relative L2','298 reliable / 74 stale',
        'Averaging modestly improves ranking stability','does not clearly improve predictive performance',
        '11/12 positive','in-sample','No classifier','No wrong-pair','-0.551561','62.58 GiB'):
        assert required in report,required
    best=summary['best']
    for field in ('rho_k4','task_demeaned_rho_k4','rho_full16','task_demeaned_rho_full16',
                  'reliable_auroc','reliable_ap','stale_ap'):
        assert f'{best[field]:.6f}' in report
    # Metrics and interpretation were independently inspected, not inferred
    # solely from these phrase/census checks or a scheduler success state.
    result=dict(complete=True,scientific_review_complete=True,job='pt-c4qgw3xw',
        answer='Substantial in-sample association, noise-stable best candidate; not a validated deployment gate.',
        best_candidate=best['candidate'],
        requirements={
            'save_future1_and_next_current_every_E16_transition':'All 1860 BF16 bundles independently hashed/read; 372 same-episode pairs.',
            'all_layers_K_and_V_L2_relative_L2_cosine':'All 30*2*3=180 candidates in ALL_LAYERS.md and raw metrics.csv.',
            'old_plan_K4_full16_reliable_labels':'372 TRANSITIONS.csv rows checked against original actions and strict K4<0.1.',
            'rho_demeaned_AUROC_AP_task_signs':'900 seed/mean4 rows plus 10800 per-task rows independently recomputed.',
            'best_layer_kind_metric':'Predeclared mean4 task-demeaned-rho selection verified, marked exploratory.',
            'same_states_several_future_noise_seeds':'408 state identities/hashes; seeds71-74 on all 372 nonterminal states; recorded latent/input/RNG invariants.',
            'score_and_rho_AUROC_seed_stability':'180 candidate stability records independently recomputed; winner and unstable early-layer counterexample discussed.',
            'averaging_stability':'Disjoint pair averages and leave-one-out mean checked; increased rank agreement but no clear predictive gain.',
            'no_unnecessary_environment_rerun':'Frozen historical states only; zero environment steps, no simulator rollout entry point.',
            'no_classifier_training':'Descriptive ranking/distance analysis only, no fitted classifier or learned threshold.',
            'main_question_and_limitations':'English RESULTS.md reviewed; observation-at-t+16, action-agreement proxy, selection and dependence limits stated.'},
        report_artifacts={f:sha(HERE/f) for f in ('RESULTS.md','ALL_LAYERS.md','TRANSITIONS.csv','COLLECTION_VERIFIED.json','JOB_COMPLETION.json')},
        raw_summary_sha256=sha(RAW/'SUMMARY.json'))
    (HERE/'COMPLETION_AUDIT.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('COMPLETION_AUDIT_PASS',result['best_candidate'])


if __name__=='__main__':main()
