"""Offline summaries of measured samples; never invokes a model or solver."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr


def truth(value):
    return str(value).lower() in ('true','1')


def sigma_region(sigma):
    if not 0<=sigma<=1:raise ValueError('sigma outside [0,1]')
    index=min(int(sigma*5),4)
    return ['[0.0,0.2)','[0.2,0.4)','[0.4,0.6)','[0.6,0.8)','[0.8,1.0]'][index]


def metrics(rows):
    resolved=[r for r in rows if truth(r['reference_resolved'])]
    all_accepted=[r for r in rows if float(r['est_error'])<=1]
    accepted=[r for r in resolved if float(r['est_error'])<=1]
    false_accepts=sum(float(r['true_error'])>1 for r in accepted)
    unknown=sum(not truth(r['reference_resolved']) for r in all_accepted)
    est=np.array([float(r['est_error']) for r in resolved]);actual=np.array([float(r['true_error']) for r in resolved])
    under=actual[actual>est]/(est[actual>est]+1e-12)
    defined=len(est)>1 and np.ptp(est)>0 and np.ptp(actual)>0
    return {'candidates':len(rows),'distinct_state_anchor_endpoints':len({(r['state_id'],str(r['k']),float(r['candidate_h'])) for r in rows}),
            'resolved_candidates':len(resolved),'unresolved_candidates':len(rows)-len(resolved),
            'estimator_accepted_all':len(all_accepted),'accepted_reference_resolved':len(accepted),
            'accepted_reference_unresolved':unknown,'false_accepts_resolved':false_accepts,
            'far_resolved':false_accepts/len(accepted) if accepted else None,
            'unresolved_proxy_far_lower':false_accepts/len(all_accepted) if all_accepted else None,
            'unresolved_proxy_far_upper':(false_accepts+unknown)/len(all_accepted) if all_accepted else None,
            'false_rejects_resolved':sum(float(r['est_error'])>1 and float(r['true_error'])<=1 for r in resolved),
            'clipped_candidates':sum(truth(r.get('clipped',False)) for r in rows),
            'pearson':float(pearsonr(est,actual).statistic) if defined else None,
            'spearman':float(spearmanr(est,actual).statistic) if defined else None,
            'underestimated_candidates':len(under),
            **{f'under_ratio_{name}':float(np.percentile(under,p)) if len(under) else None
               for name,p in [('median',50),('p90',90),('p95',95),('p99',99),('max',100)]}}


def write(path,rows):
    if not rows:return
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def grouped(rows,keys):
    groups={}
    for row in rows:groups.setdefault(tuple(row[key] for key in keys),[]).append(row)
    return [dict(zip(keys,key))|metrics(values) for key,values in sorted(groups.items())]


def summarize(root):
    with (root/'audit_samples.csv').open(newline='') as stream:rows=list(csv.DictReader(stream))
    if not rows:raise ValueError('No measured samples; cannot produce numerical audit result')
    identities=[(r['state_id'],r['k'],r['rho']) for r in rows]
    if len(set(identities))!=len(rows):raise ValueError('Duplicate state-anchor-candidate label')
    for r in rows:
        r['sigma_region']=sigma_region(float(r['sigma_cur']))
        assert float(r['est_error'])>=0 and float(r['true_error'])>=0
        assert truth(r['accepted_est'])==(float(r['est_error'])<=1)
        assert truth(r['safe_true'])==(float(r['true_error'])<=1)
        assert truth(r['false_accept'])==(truth(r['accepted_est']) and not truth(r['safe_true']))
    # Task/suite rows precede pooled summaries; no fitting or group-specific scales.
    write(root/'audit_by_task.csv',grouped(rows,['suite','task','rho']))
    write(root/'audit_by_suite.csv',grouped(rows,['suite','rho']))
    write(root/'audit_by_sigma.csv',grouped(rows,['sigma_region','rho']))
    write(root/'audit_by_rho.csv',grouped(rows,['rho']))
    write(root/'audit_summary.csv',[{'population':'all_requested_candidates',**metrics(rows)},
                                   {'population':'unclipped_candidates_only',**metrics([r for r in rows if not truth(r.get('clipped',False))])}])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();summarize(args.root)
