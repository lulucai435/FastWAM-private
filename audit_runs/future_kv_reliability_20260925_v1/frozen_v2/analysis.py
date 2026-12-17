"""Descriptive, seed-aware reliability statistics. No fitted classifier."""
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

SEEDS = (71,72,73,74)
KINDS = ('K','V')
METRICS = ('l2','relative_l2','cosine_distance')


def distances(future, current):
    """Arrays [layers, K/V, tokens, channels]; return [layers,K/V,metric]."""
    a,b=np.asarray(future,dtype=np.float64),np.asarray(current,dtype=np.float64)
    if a.shape!=b.shape or a.ndim!=4 or a.shape[1]!=2 or not a.size:
        raise ValueError('Invalid KV shapes')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite KV')
    axis=(-2,-1)
    na=np.sqrt(np.sum(a*a,axis=axis));nb=np.sqrt(np.sum(b*b,axis=axis))
    if np.any(na==0) or np.any(nb==0):
        raise ValueError('Undefined cosine for zero-norm KV')
    l2=np.sqrt(np.sum((a-b)**2,axis=axis))
    cos=1-np.clip(np.sum(a*b,axis=axis)/(na*nb),-1,1)
    return np.stack((l2,l2/np.maximum(nb,1e-12),cos),axis=-1)


def rho(x,y):
    x,y=np.asarray(x),np.asarray(y)
    if len(x)<3 or np.unique(x).size<2 or np.unique(y).size<2:
        return None
    return float(spearmanr(x,y).statistic)


def demean(values,tasks):
    result=np.asarray(values,dtype=np.float64).copy()
    tasks=np.asarray(tasks)
    for t in np.unique(tasks):
        mask=tasks==t
        result[mask]-=result[mask].mean()
    return result


def classification(score,positive):
    score=np.asarray(score,dtype=np.float64);positive=np.asarray(positive,dtype=bool)
    p=int(positive.sum());n=len(positive)-p
    if not p or not n:
        return dict(auroc=None,ap=None,reason='single_class')
    auc=(rankdata(score)[positive].sum()-p*(p+1)/2)/(p*n)
    order=np.argsort(-score,kind='stable')
    ranked=score[order];labels=positive[order]
    ends=np.r_[np.flatnonzero(np.diff(ranked)),len(score)-1]
    tp=np.cumsum(labels)[ends]
    ap=np.sum(np.diff(np.r_[0,tp])/p*(tp/(ends+1)))
    return dict(auroc=float(auc),ap=float(ap),reason=None)


def describe(score,k4,full,tasks):
    reliable=np.asarray(k4)<.1
    r=classification(-np.asarray(score),reliable)
    s=classification(score,~reliable)
    pooled=rho(score,k4)
    return dict(n=len(score),reliable=int(reliable.sum()),stale=int((~reliable).sum()),
        reliable_fraction=float(reliable.mean()),rho_k4=pooled,
        rho_full16=rho(score,full),task_demeaned_rho_k4=rho(demean(score,tasks),demean(k4,tasks)),
        task_demeaned_rho_full16=rho(demean(score,tasks),demean(full,tasks)),
        reliable_auroc=r['auroc'],reliable_ap=r['ap'],stale_auroc=s['auroc'],stale_ap=s['ap'],
        classification_undefined_reason=r['reason'],
        rho_undefined_reason='fewer_than_3_or_constant' if pooled is None else None)


def stability(scores):
    """[transitions,4]; disjoint mean pairs avoid shared-seed optimism."""
    std=np.std(scores,axis=1,ddof=1)
    rel=std/np.maximum(np.abs(np.mean(scores,axis=1)),1e-12)
    pairs=[dict(seeds=[SEEDS[i],SEEDS[j]],rho=rho(scores[:,i],scores[:,j]))
           for i,j in itertools.combinations(range(4),2)]
    halves=[((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2))]
    halves=[dict(first=[SEEDS[i] for i in a],second=[SEEDS[i] for i in b],
        rho=rho(scores[:,a].mean(axis=1),scores[:,b].mean(axis=1))) for a,b in halves]
    loo=[dict(seed=SEEDS[i],rho=rho(scores[:,i],np.delete(scores,i,axis=1).mean(axis=1))) for i in range(4)]
    return dict(score_std_mean=float(std.mean()),score_std_median=float(np.median(std)),
        score_std_p95=float(np.quantile(std,.95)),relative_std_median=float(np.median(rel)),
        relative_std_p95=float(np.quantile(rel,.95)),pairwise_seed_rho=pairs,
        disjoint_pair_mean_rho=halves,seed_vs_other_three_rho=loo)


def validate_inputs(catalog,scores):
    transitions=catalog['transitions'];states=catalog['states']
    if scores.shape!=(len(transitions),4,30,2,3) or not np.isfinite(scores).all():
        raise ValueError('Missing seeds/layers/scores or nonfinite values')
    if catalog['seeds']!=list(SEEDS):
        raise ValueError('Changed seed identities')
    seen=set()
    for t in transitions:
        key=tuple(t['key'])
        if key in seen:
            raise ValueError('Duplicate transition')
        seen.add(key)
        p,c=states[t['previous_state']],states[t['current_state']]
        if (p['key'][:3]!=c['key'][:3] or c['key']!=t['key'] or
            p['key'][3]+1!=c['key'][3] or c['env_step']-p['env_step']!=16 or
            not p['has_next'] or not c['has_previous']):
            raise ValueError('Not an adjacent E16 transition')
        if bool(t['reliable'])!=(t['k4_rmse']<.1):
            raise ValueError('Changed reliability threshold')
    expected={tuple(s['key']) for s in states if s['has_previous']}
    if seen!=expected:
        raise ValueError('Incomplete transition census')


def summarize(catalog,scores):
    validate_inputs(catalog,scores)
    tr=catalog['transitions']
    k4=np.array([r['k4_rmse'] for r in tr]);full=np.array([r['full16_rmse'] for r in tr])
    tasks=np.array([f"{r['key'][0]}/task{r['key'][1]}" for r in tr])
    table,per_task,stable=[],[],[]
    for layer,kind,metric in itertools.product(range(30),range(2),range(3)):
        name=f'l{layer:02d}/{KINDS[kind]}/{METRICS[metric]}'
        values=scores[:,:,layer,kind,metric]
        rows=[]
        for seed,signal in [*(zip(SEEDS,values.T)),('mean4',values.mean(axis=1))]:
            row=dict(candidate=name,seed=seed,**describe(signal,k4,full,tasks))
            signs=dict(positive=0,negative=0,zero=0,undefined=0)
            for task in sorted(set(tasks)):
                mask=tasks==task
                sub=dict(candidate=name,seed=seed,task=task,**describe(signal[mask],k4[mask],full[mask],tasks[mask]))
                r=sub['rho_k4'];sign='undefined' if r is None else 'positive' if r>0 else 'negative' if r<0 else 'zero'
                signs[sign]+=1
                per_task.append(sub)
            row.update({f'tasks_{k}':v for k,v in signs.items()})
            rows.append(row);table.append(row)
        seedstats={}
        for field in ('rho_k4','task_demeaned_rho_k4','reliable_auroc','reliable_ap'):
            v=[r[field] for r in rows[:4] if r[field] is not None]
            seedstats[field+'_seed_range']=[min(v),max(v)] if v else None
        stable.append(dict(candidate=name,**stability(values),**seedstats))
    candidates=[r for r in table if r['seed']=='mean4' and r['task_demeaned_rho_k4'] is not None]
    ranked=sorted(candidates,key=lambda r:(-r['task_demeaned_rho_k4'],
        -(r['reliable_auroc'] if r['reliable_auroc'] is not None else -1),r['candidate']))
    return dict(transitions=len(tr),reliable=int((k4<.1).sum()),stale=int((k4>=.1).sum()),
        table=table,per_task=per_task,stability=stable,best=ranked[0] if ranked else None,
        selection='Exploratory highest mean4 task-demeaned K4 rho; then reliable AUROC; then lexical name')


def csv_write(path,rows):
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def render(result):
    def n(x): return 'NA' if x is None else f'{x:.6f}'
    b=result['best']
    lines=['# Future-KV reliability audit','',
        'Offline replay of historical E16 states; no environment rerun or classifier training.',
        f"Transitions: {result['transitions']}; reliable: {result['reliable']}; stale: {result['stale']}.",
        'Labels are original normalized-action K4 RMSE < 0.1; full16 residuals are also reported.',
        'The next-current reference is joint-path slot0. Future slot1 is noisy, native post-RoPE KV, not a denoised prediction.',
        '', '## Exploratory best candidate','']
    if b:
        lines += [f"{b['candidate']}: mean4 rho={n(b['rho_k4'])}, task-demeaned rho={n(b['task_demeaned_rho_k4'])}, reliable AUROC={n(b['reliable_auroc'])}, AP={n(b['reliable_ap'])}.",
                  f"Positive/negative/zero/undefined task correlations: {b['tasks_positive']}/{b['tasks_negative']}/{b['tasks_zero']}/{b['tasks_undefined']}."]
    else:
        lines+=['No candidate has a defined task-demeaned correlation.']
    lines+=['','Selection is in-sample across 180 candidates, not held-out performance. No score sign or seed was optimized.',
        'AP must be compared with class prevalence. Transitions are dependent within 36 episodes.',
        'The score is available only after observing t+16; action-tail agreement is not proof of execution safety.',
        '', '## All layers, K/V and distances (mean of four scalar scores)','',
        '| Candidate | K4 rho | Demeaned rho | Full16 rho | Reliable AUROC | Reliable AP | Positive tasks |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in result['table']:
        if r['seed']=='mean4':
            lines.append(f"| {r['candidate']} | {n(r['rho_k4'])} | {n(r['task_demeaned_rho_k4'])} | {n(r['rho_full16'])} | {n(r['reliable_auroc'])} | {n(r['reliable_ap'])} | {r['tasks_positive']} |")
    lines+=['','Complete seed-level and stale-class metrics: `metrics.csv`; per-task metrics: `per_task.csv`;',
        'all score variability, seed correlations and disjoint-half averaging checks: `SUMMARY.json`.',
        'Scientific interpretation and the averaging-stability conclusion require final artifact review.']
    return '\n'.join(lines)+'\n'
