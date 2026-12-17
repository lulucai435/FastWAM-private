"""Merge Phase-2 adaptive states, summarize diagnostics, and make required plots."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr,spearmanr

from summarize_local_integration_error import sigma_region


def write_csv(path,rows):
    if not rows:raise ValueError(f'No rows for {path}')
    fields=[]
    for row in rows:
        for key in row:
            if key not in fields:fields.append(key)
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def percentile(values,p):
    return float(np.percentile(values,p)) if len(values) else None


def correlations(left,right):
    left=np.asarray(left,dtype=np.float64);right=np.asarray(right,dtype=np.float64)
    defined=len(left)>1 and np.ptp(left)>0 and np.ptp(right)>0
    return ((float(pearsonr(left,right).statistic),float(spearmanr(left,right).statistic))
            if defined else (None,None))


def step_metrics(steps):
    controller=[row for row in steps if row['controller_step']]
    resolved=[row for row in controller if row['reference_resolved']]
    false_accepts=[row for row in resolved if row['false_accept']]
    est=np.array([row['estimated_error'] for row in resolved],dtype=np.float64)
    true=np.array([row['true_error'] for row in resolved],dtype=np.float64)
    under=true[true>est]/(est[true>est]+1e-12)
    pearson,spearman=correlations(est,true)
    result={'controller_steps':len(controller),'resolved_steps':len(resolved),
            'unresolved_steps':len(controller)-len(resolved),'false_accepts':len(false_accepts),
            'adaptive_path_far':len(false_accepts)/len(resolved) if resolved else None,
            'pearson':pearson,'spearman':spearman,
            'max_true_local_error':float(true.max()) if len(true) else None,
            'rho_mean':float(np.mean([row['rho_selected'] for row in controller])) if controller else None,
            'rho_median':float(np.median([row['rho_selected'] for row in controller])) if controller else None,
            'rho_p95':percentile([row['rho_selected'] for row in controller],95),
            'rho_max_observed':max((row['rho_selected'] for row in controller),default=None),
            'rho_cap_hits':sum(row['rho_cap_hit'] for row in controller),
            'rho_cap_hit_fraction':sum(row['rho_cap_hit'] for row in controller)/len(controller) if controller else None,
            'nonmonotonic_searches':sum(not row['monotonic'] for row in controller),
            **{f'under_ratio_{name}':percentile(under,p) for name,p in
               [('median',50),('p90',90),('p95',95),('p99',99),('max',100)]}}
    for part in ('arm','gripper'):
        part_est=np.array([row[f'{part}_est_error'] for row in resolved]);part_true=np.array([row[f'{part}_true_error'] for row in resolved])
        part_under=part_true[part_true>part_est]/(part_est[part_true>part_est]+1e-12)
        _,part_spearman=correlations(part_est,part_true)
        result[f'{part}_spearman']=part_spearman
        result[f'{part}_under_ratio_p95']=percentile(part_under,95)
        result[f'{part}_max_true_error']=float(part_true.max()) if len(part_true) else None
    return result


def state_metrics(states):
    nfe=np.array([row['adaptive_nfe'] for row in states],dtype=np.float64)
    reduction=1-nfe/10
    adaptive_endpoint=np.array([row['final_endpoint_error_vs_dense'] for row in states])
    fixed_endpoint=np.array([row['fixed10_endpoint_error_vs_dense'] for row in states])
    return {'states':len(states),'nfe_mean':float(nfe.mean()),'nfe_median':float(np.median(nfe)),
            'nfe_p25':percentile(nfe,25),'nfe_p75':percentile(nfe,75),
            'nfe_min':int(nfe.min()),'nfe_max':int(nfe.max()),
            'fraction_nfe_lt_10':float(np.mean(nfe<10)),'fraction_nfe_le_5':float(np.mean(nfe<=5)),
            'nfe_reduction_mean':float(reduction.mean()),'nfe_reduction_median':float(np.median(reduction)),
            'adaptive_endpoint_wrms_mean':float(adaptive_endpoint.mean()),
            'adaptive_endpoint_wrms_median':float(np.median(adaptive_endpoint)),
            'adaptive_endpoint_wrms_p95':percentile(adaptive_endpoint,95),
            'adaptive_endpoint_wrms_max':float(adaptive_endpoint.max()),
            'fixed10_endpoint_wrms_mean':float(fixed_endpoint.mean()),
            'fixed10_endpoint_wrms_median':float(np.median(fixed_endpoint)),
            'fixed10_endpoint_wrms_p95':percentile(fixed_endpoint,95),
            'fixed10_endpoint_wrms_max':float(fixed_endpoint.max())}


def grouped(states,steps,key):
    values=[]
    for label in sorted({row[key] for row in states}):
        group_states=[row for row in states if row[key]==label]
        group_steps=[row for row in steps if row[key]==label]
        values.append({key:label,**state_metrics(group_states),**step_metrics(group_steps)})
    return values


def make_plots(output,states,steps,by_task,by_sigma):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    plots=output/'plots';plots.mkdir()
    nfe=np.array([row['adaptive_nfe'] for row in states]);endpoint=np.array([row['final_endpoint_error_vs_dense'] for row in states])
    fig,ax=plt.subplots();ax.scatter(nfe,endpoint,s=22,alpha=.7);ax.set(xlabel='adaptive NFE',ylabel='endpoint WRMS vs dense')
    fig.tight_layout();fig.savefig(plots/'endpoint_error_vs_adaptive_nfe.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots();bins=np.arange(nfe.min()-.5,nfe.max()+1.5);ax.hist(nfe,bins=bins)
    ax.set(xlabel='adaptive NFE',ylabel='states');fig.tight_layout();fig.savefig(plots/'adaptive_nfe_histogram.png',dpi=170);plt.close(fig)
    controller=[row for row in steps if row['controller_step']]
    fig,ax=plt.subplots();ax.hist([row['rho_selected'] for row in controller],bins=30)
    ax.axvline(4,color='k',linestyle='--');ax.set(xlabel='selected rho',ylabel='adaptive steps')
    fig.tight_layout();fig.savefig(plots/'rho_distribution.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots();ax.bar([row['sigma_region'] for row in by_sigma],[row['adaptive_path_far'] for row in by_sigma])
    ax.set(xlabel='sigma region',ylabel='adaptive-path FAR');ax.tick_params(axis='x',rotation=25)
    fig.tight_layout();fig.savefig(plots/'adaptive_far_by_sigma.png',dpi=170);plt.close(fig)
    resolved=[row for row in controller if row['reference_resolved']];floor=1e-8
    est=np.maximum([row['estimated_error'] for row in resolved],floor);true=np.maximum([row['true_error'] for row in resolved],floor)
    fig,ax=plt.subplots();ax.scatter(est,true,s=8,alpha=.4);limit=max(max(est),max(true));ax.plot([floor,limit],[floor,limit],'k--')
    ax.set(xscale='log',yscale='log',xlabel='estimated WRMS',ylabel='true WRMS')
    fig.tight_layout();fig.savefig(plots/'adaptive_estimated_vs_true.png',dpi=170);plt.close(fig)
    labels=[row['task'] for row in by_task];positions=np.arange(len(labels));fig,axis1=plt.subplots(figsize=(10,5))
    axis2=axis1.twinx();axis1.bar(positions-.2,[row['nfe_mean'] for row in by_task],width=.4,label='mean NFE')
    axis2.bar(positions+.2,[row['adaptive_endpoint_wrms_mean'] for row in by_task],width=.4,color='tab:orange',label='endpoint WRMS')
    axis1.set_xticks(positions,labels,rotation=70,ha='right');axis1.set_ylabel('mean adaptive NFE');axis2.set_ylabel('mean endpoint WRMS')
    fig.tight_layout();fig.savefig(plots/'per_task_nfe_and_endpoint.png',dpi=170);plt.close(fig)


def write_readme(output,summary,by_task,by_suite,by_sigma):
    worst_task=max(by_task,key=lambda row:row['adaptive_path_far'] if row['adaptive_path_far'] is not None else -1)
    worst_suite=max(by_suite,key=lambda row:row['adaptive_path_far'] if row['adaptive_path_far'] is not None else -1)
    worst_sigma=max(by_sigma,key=lambda row:row['adaptive_path_far'] if row['adaptive_path_far'] is not None else -1)
    text=f"""# Fast-WAM Phase 2 — Offline Adaptive Integration Replay

This audit runs one complete adaptive sigma trajectory for each of 72 frozen planning
states. It does not execute actions in an environment. The controller uses only cached
consecutive velocities and fixed `atol=0.001`, `rtol=0.01`, `rho_max=4`; dense references
are computed only after the adaptive path is frozen.

## Primary results

- Adaptive-path FAR: `{summary['adaptive_path_far']}` ({summary['false_accepts']}/{summary['resolved_steps']} resolved controller steps).
- Phase-1 FAR baselines: all requested candidates `{summary['phase1_far_all_requested']}`; unclipped candidates `{summary['phase1_far_unclipped']}`. Adaptive minus Phase-1-unclipped FAR: `{summary['adaptive_far_delta_vs_phase1_unclipped']}`.
- Adaptive NFE: mean `{summary['nfe_mean']:.3f}`, median `{summary['nfe_median']:.3f}`, P25/P75 `{summary['nfe_p25']:.3f}/{summary['nfe_p75']:.3f}`, range `{summary['nfe_min']}-{summary['nfe_max']}`.
- Fraction with NFE < 10: `{summary['fraction_nfe_lt_10']:.3f}`; fraction with NFE <= 5: `{summary['fraction_nfe_le_5']:.3f}`.
- Mean theoretical NFE reduction against Fixed-10: `{summary['nfe_reduction_mean']:.3f}`. This is not a wall-clock speedup claim.
- Adaptive endpoint WRMS vs dense: median `{summary['adaptive_endpoint_wrms_median']:.4f}`, P95 `{summary['adaptive_endpoint_wrms_p95']:.4f}`, max `{summary['adaptive_endpoint_wrms_max']:.4f}`.
- Fixed-10 endpoint WRMS vs dense: median `{summary['fixed10_endpoint_wrms_median']:.4f}`, P95 `{summary['fixed10_endpoint_wrms_p95']:.4f}`.
- Selected rho: mean `{summary['rho_mean']:.3f}`, median `{summary['rho_median']:.3f}`, max `{summary['rho_max_observed']:.3f}`; cap-hit fraction `{summary['rho_cap_hit_fraction']:.3f}`.
- Non-monotonic candidate-error searches: `{summary['nonmonotonic_searches']}`.

Worst observed grouped FAR values (not fitted or used by the controller): task
`{worst_task['task']}` = `{worst_task['adaptive_path_far']}`, suite
`{worst_suite['suite']}` = `{worst_suite['adaptive_path_far']}`, sigma region
`{worst_sigma['sigma_region']}` = `{worst_sigma['adaptive_path_far']}`.

## Interpretation

The final Go/No-Go decision must jointly consider adaptive-path FAR, NFE reduction,
endpoint error against the dense reference, and task/suite/sigma drift. A low pooled FAR
alone is not sufficient. No task-specific fitting or post-hoc tolerance calibration is
performed in this report.

## Artifacts

- `adaptive_states.csv`: one row per frozen planning state.
- `adaptive_steps.csv`: bootstrap and every accepted adaptive step.
- `adaptive_summary.csv`: pooled NFE, FAR, endpoint, rho, and component diagnostics.
- `adaptive_by_task.csv`, `adaptive_by_suite.csv`, `adaptive_by_sigma.csv`: grouped diagnostics.
- `endpoint_errors.csv`: endpoint comparisons against dense and Fixed-10 references.
- `reference_convergence.csv`: local and endpoint 50/100/200 convergence evidence.
- `phase1_comparison.csv`: adaptive-path FAR beside the frozen Phase-1 baselines.
- `VERIFICATION.json`: independent structural and numerical verification.
- `plots/`: six requested diagnostic figures.
"""
    (output/'README.md').write_text(text)


def phase1_baseline(path):
    rows=list(csv.DictReader(path.open()))
    lookup={row['population']:row for row in rows}
    all_far=float(lookup['all_requested_candidates']['far_resolved'])
    unclipped_far=float(lookup['unclipped_candidates_only']['far_resolved'])
    return {'phase1_far_all_requested':all_far,'phase1_far_unclipped':unclipped_far}


def finalize(raw,output,phase1_summary):
    if output.exists():raise FileExistsError(f'Refusing to overwrite final replay: {output}')
    states=[];steps=[];endpoints=[];convergence=[]
    paths=sorted((raw/'states').glob('*/state.json'))
    for path in paths:
        record=json.loads(path.read_text());states.append(record['summary']);steps.extend(record['steps']);endpoints.append(record['endpoint'])
        for row in record['steps']:
            convergence.append({key:row.get(key) for key in ('state_id','task','suite','step_idx','controller_step','sigma_prev','sigma_cur','ref_delta_50_100','ref_delta_100_200','ref_delta_to_candidate_error','reference_resolved','reference_rule')})
        convergence.append({**record['state'],'step_idx':'endpoint','controller_step':False,
                            **{key.removeprefix('ref_'):value for key,value in record['endpoint'].items() if key.startswith('ref_')}})
    if len(states)!=72:raise ValueError(f'Expected 72 states, got {len(states)}')
    if len({row['state_id'] for row in states})!=72:raise ValueError('Duplicate state IDs')
    output.mkdir(parents=True)
    write_csv(output/'adaptive_states.csv',states);write_csv(output/'adaptive_steps.csv',steps)
    write_csv(output/'endpoint_errors.csv',endpoints);write_csv(output/'reference_convergence.csv',convergence)
    baseline=phase1_baseline(phase1_summary)
    summary={**state_metrics(states),**step_metrics(steps),**baseline}
    summary['adaptive_far_delta_vs_phase1_unclipped']=summary['adaptive_path_far']-baseline['phase1_far_unclipped']
    write_csv(output/'adaptive_summary.csv',[summary])
    write_csv(output/'phase1_comparison.csv',[{'metric':'far_resolved','adaptive_path':summary['adaptive_path_far'],
                                               'phase1_all_requested':baseline['phase1_far_all_requested'],
                                               'phase1_unclipped':baseline['phase1_far_unclipped'],
                                               'adaptive_minus_phase1_unclipped':summary['adaptive_far_delta_vs_phase1_unclipped']}])
    by_task=grouped(states,steps,'task');by_suite=grouped(states,steps,'suite')
    controller=[row for row in steps if row['controller_step']]
    for row in controller:row['sigma_region']=sigma_region(float(row['sigma_prev']))
    by_sigma=[]
    for region in sorted({row['sigma_region'] for row in controller}):
        by_sigma.append({'sigma_region':region,**step_metrics([row for row in controller if row['sigma_region']==region])})
    write_csv(output/'adaptive_by_task.csv',by_task);write_csv(output/'adaptive_by_suite.csv',by_suite);write_csv(output/'adaptive_by_sigma.csv',by_sigma)
    make_plots(output,states,steps,by_task,by_sigma);write_readme(output,summary,by_task,by_suite,by_sigma)
    result={'states':len(states),'steps':len(steps),'controller_steps':summary['controller_steps']}
    print(json.dumps(result,indent=2));return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--raw',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase1-summary',type=Path,required=True)
    args=parser.parse_args();finalize(args.raw,args.output,args.phase1_summary)


if __name__=='__main__':main()
