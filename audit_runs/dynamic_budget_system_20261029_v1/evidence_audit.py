"""Read-only audit of sealed exploratory measurements; never fits a new selector."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'budget_indicators_20261028_v1'
sys.path.insert(0, str(SOURCE))
import analysis as a

def stats(x):
    return dict(mean=float(x.mean()), minimum=float(x.min()), maximum=float(x.max()),
                quantiles_10_50_90=np.quantile(x,[.1,.5,.9]).tolist(), positive=int((x>0).sum()),
                negative=int((x<0).sum()), zero=int((x==0).sum()))

def corr(x,y):
    # Exact average ranks, so constant/tied features are handled explicitly.
    def rank(v):
        order=np.argsort(v,kind='stable'); out=np.empty(len(v),float);start=0
        while start<len(v):
            end=start+1
            while end<len(v) and v[order[end]]==v[order[start]]:end+=1
            out[order[start:end]]=(start+end-1)/2;start=end
        return out
    x,y=rank(x),rank(y)
    if x.std()==0 or y.std()==0:return None
    return float(np.corrcoef(x,y)[0,1])

def support(e,c):
    base=e[:,3,None]
    high=c>165;low=c<165
    lower=(base-e[:,high])/(c[high]-165)
    upper=(e[:,low]-base)/(165-c[low])
    lo=max(0.,float(lower.max())); hi=float(upper.min())
    lam=(lo+hi)/2
    margin=e-e[:,3,None]+lam*(c-165)
    return dict(lambda_lower=lo,lambda_upper=hi,nonempty=lo<=hi,
                chosen_lambda=lam,min_margin=float(margin.min()),
                min_other_budget_margin=float(np.delete(margin,3,axis=1).min()),
                lower_binding_index=np.unravel_index(lower.argmax(),lower.shape),
                upper_binding_index=np.unravel_index(upper.argmin(),upper.shape))

def describe(rows,e,c):
    result=dict(n=len(rows),episodes=len({r['episode_index'] for r in rows}),
                tasks=len({r['task_index'] for r in rows}),
                benefits={'50_to_25':stats(e[:,3]-e[:,1]),'50_to_40':stats(e[:,3]-e[:,2]),
                          '50_to_full':stats(e[:,3])},
                support_mean_rmse=support(e,c),support_mse=support(e**2,c),
                adjacent_reversal_counts=[int((e[:,j+1]<e[:,j]).sum()) for j in range(7)],
                error_rank_spearman=[[corr(e[:,j],e[:,k]) for k in range(1,8)] for j in range(1,8)],
                per_task={})
    for t in sorted({r['task_index'] for r in rows}):
        mask=np.array([r['task_index']==t for r in rows]);ee=e[mask]
        result['per_task'][str(t)]=dict(n=int(mask.sum()),e50=stats(ee[:,3]),benefit50to25=stats(ee[:,3]-ee[:,1]))
    return result

def main():
    rows,arrays=a.load('world','test');dev,da=a.load('world','development')
    e=a.errors(arrays['normal_actions'],arrays['reference']).astype(float)
    de=a.errors(da['normal_actions'],da['reference']).astype(float);c=a.costs('normal');n=len(rows)
    frozen=a.read(SOURCE/'fit/world/SELECTION.json');results=a.read(SOURCE/'evaluation/world/RESULTS.json')
    report=dict(scope='Retrospective exploratory evidence audit. No new selector fit, no test-driven hyperparameter selection.',
        budgets=list(a.BUDGETS),calls=c.tolist(),test=describe(rows,e,c),
        development={split:describe([r for r in dev if r['split']==split],de[np.array([r['split']==split for r in dev])],c) for split in ('train','validation')},
        frontiers={},frozen_model_ranking={},data_reuse=a.read(SOURCE/'DATA_REUSE_AUDIT.json'))
    choices={}
    for target in (165,192,232):
        ix=a.oracle(e,c,target*n);choices['oracle'+str(target)]=ix
        oracle=a.summary(e,c,ix)
        # Exact expectation under permutation, preserving this exact oracle histogram.
        rand=float(np.mean(e,axis=0)@np.bincount(ix,minlength=len(c))/n)
        bestmix=[]
        for j in range(len(c)):
            for k in range(j+1,len(c)):
                if not min(c[j],c[k])<=target<=max(c[j],c[k]):continue
                w=(target-c[k])/(c[j]-c[k])
                err=w*e[:,j].mean()+(1-w)*e[:,k].mean()
                bestmix.append((float(err),j,k,float(w)))
        opt=min(bestmix)
        report['frontiers'][str(target)]=dict(oracle=oracle,oracle_histogram_random_expected_rmse=rand,
            best_state_independent_random_mix=dict(expected_rmse=opt[0],budgets=[a.BUDGETS[opt[1]],a.BUDGETS[opt[2]]],first_fraction=opt[3],mean_calls=target),
            oracle_vs_its_random_percent=100*(rand-oracle['mean_rmse8'])/rand,
            oracle_vs_best_random_mix_percent=100*(opt[0]-oracle['mean_rmse8'])/opt[0])
    for group,rr,aa,ee in [('development',dev,da,de),('test',rows,arrays,e)]:
        fs,_=a.features('world',aa,transform=frozen['transform'])
        group_result={}
        splits=('train','validation') if group=='development' else ('test',)
        for name,(scheme,x) in fs.items():
            pred=a.risk(frozen['models'][name]['model'],x,scheme)
            group_result[name]={split:{
                'e50_spearman':corr(pred[mask,3],ee[mask,3]),
                'benefit50to25_spearman':corr(pred[mask,3]-pred[mask,1],ee[mask,3]-ee[mask,1])}
                for split in splits for mask in [np.array([r['split']==split for r in rr])]}
        report['frozen_model_ranking'][group]=group_result
    (ROOT/'EVIDENCE_NUMBERS.json').write_text(json.dumps(report,indent=2,default=lambda o:int(o))+'\n')
    np.savez_compressed(ROOT/'evidence_arrays.npz',errors=e,calls=c,state_ids=[r['id'] for r in rows],**choices)
    source_files=[SOURCE/'MANIFEST.json',SOURCE/'evaluation/world/RESULTS.json',SOURCE/'evaluation/world/COMPLETE.json',SOURCE/'fit/world/SELECTION.json',SOURCE/'DATA_REUSE_AUDIT.json']
    source_files += [SOURCE/'collected/world'/group/f'{r["id"]:05d}'/'COMPLETE.json' for group,rr in [('test',rows),('development',dev)] for r in rr]
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    (ROOT/'EVIDENCE_PROVENANCE.json').write_text(json.dumps(dict(script_sha256=sha(Path(__file__)),verified_state_receipts=True,sources={str(p):sha(p) for p in source_files}),indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['frontiers','frozen_model_ranking']},indent=2))
    print('TEST_SUPPORT',report['test']['support_mean_rmse'],report['test']['support_mse'])
    print('TEST_BENEFITS',report['test']['benefits'])

if __name__=='__main__':main()
