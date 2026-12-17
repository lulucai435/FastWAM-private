"""Frozen development-selected budget routers and exploratory reused-test evaluation."""
import argparse
import time
import numpy as np
from trial import ROOT, BUDGETS, CALLS, read, dump, sha, seal, checked, records, state_dir

TARGETS = (165, 192, 232)
ALPHAS = (.1, 1., 10., 100.)


def load(lane, group):
    bundle = ROOT/'features'/lane/group
    if checked(bundle):
        rows = read(bundle/'ROWS.json')
        assert rows == records(group)
        with np.load(bundle/'arrays.npz') as z:
            values = {k:z[k] for k in z.files}
    else:
        assert lane == 'functional', bundle
        rows = records(group); values = {}
        for row in rows:
            folder = state_dir(lane, group, row['id']); assert checked(folder), folder
            assert read(folder/'COMPLETE.json')['input_sha256'] == row['observation_sha256']
            with np.load(folder/'arrays.npz') as z:
                for key in z.files:
                    if key.startswith('feature_') or key == 'actions':
                        values.setdefault(key, []).append(z[key])
        values = {k:np.stack(v) for k,v in values.items()}
    assert values['actions'].shape == (len(rows), 4, 32, 14)
    features = {k[8:]:v.astype(float) for k,v in values.items() if k.startswith('feature_')}
    assert features and all(v.ndim == 2 and len(v) == len(rows) and np.isfinite(v).all() for v in features.values())
    return rows, features, values['actions']


def errors(actions):
    a = np.asarray(actions, dtype=float)
    return np.sqrt(np.mean((a[:, :, :8] - a[:, 0:1, :8])**2, axis=(2, 3)))


def ridge_fit(x, y, alpha):
    x=np.asarray(x,float); y=np.asarray(y,float)
    mean=x.mean(0); scale=x.std(0); scale=np.where(scale>1e-8,scale,1.)
    z=(x-mean)/scale; center=y.mean(0)
    if z.shape[1]>len(z):
        coef=z.T@np.linalg.solve(z@z.T+alpha*np.eye(len(z)),y-center)
    else:
        coef=np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]),z.T@(y-center))
    return dict(mean=mean.tolist(),scale=scale.tolist(),center=center.tolist(),coef=coef.tolist(),alpha=float(alpha))


def predict(m,x):
    return ((np.asarray(x)-m['mean'])/m['scale'])@np.asarray(m['coef'])+m['center']


def target_labels(err, objective):
    if objective == 'log_errors': return np.log(np.maximum(err[:,1:],1e-8))
    assert objective == 'direct_gains'
    return np.column_stack([err[:,2],err[:,2]-err[:,1],err[:,2]-err[:,3]])


def reconstruct(y, objective):
    if objective == 'log_errors': rest=np.exp(np.clip(y,-30,5))
    else:
        assert objective == 'direct_gains'
        rest=np.column_stack([y[:,0]-y[:,1],y[:,0],y[:,0]-y[:,2]])
        rest=np.maximum(rest,0.)
    # Full is the same-runtime reference, so its fidelity error is zero by definition.
    return np.column_stack([np.zeros(len(y)),rest])


def allocation(pred, penalty):
    return np.argmin(pred+penalty*np.asarray(CALLS)[None]/300.,axis=1)


def penalty_for(pred,target):
    c=np.asarray(CALLS)
    candidates=[]
    for lam in np.r_[0.,np.logspace(-8,2,321)]:
        ix=allocation(pred,float(lam)); cost=float(c[ix].mean())
        candidates.append((abs(cost-target),float(lam),cost))
    _,lam,cost=min(candidates)
    return dict(penalty=lam,validation_calls=cost)


def rankcorr(x,y):
    def ranks(v):
        order=np.argsort(v,kind='stable'); out=np.empty(len(v),float); a=0
        while a<len(v):
            b=a+1
            while b<len(v) and v[order[b]]==v[order[a]]: b+=1
            out[order[a:b]]=(a+b-1)/2; a=b
        return out
    x,y=ranks(np.asarray(x)),ranks(np.asarray(y))
    if x.std()<1e-12 or y.std()<1e-12:return None
    return float(np.corrcoef(x,y)[0,1])


def fit(lane):
    out=ROOT/'fit'/lane
    if checked(out):return
    rows,features,actions=load(lane,'development')
    tr=np.array([i for i,r in enumerate(rows) if r['split']=='train'])
    va=np.array([i for i,r in enumerate(rows) if r['split']=='validation'])
    assert len(tr) and len(va)
    assert not {rows[i]['episode_index'] for i in tr}&{rows[i]['episode_index'] for i in va}
    err=errors(actions); models={}
    for family,x in sorted(features.items()):
        for objective in ('log_errors','direct_gains'):
            y=target_labels(err,objective)
            ys=np.maximum(y[tr].std(0),1e-8)
            candidates=[]
            for alpha in ALPHAS:
                model=ridge_fit(x[tr],y[tr],alpha)
                raw=predict(model,x[va]); loss=float(np.mean(((raw-y[va])/ys)**2))
                candidates.append((loss,alpha,model))
            loss,alpha,model=min(candidates,key=lambda v:(v[0],v[1]))
            pred=reconstruct(predict(model,x[va]),objective)
            name=family+'__'+objective
            models[name]=dict(family=family,objective=objective,model=model,features=x.shape[1],
                validation_normalized_target_mse=loss,
                operating_points={str(t):penalty_for(pred,t) for t in TARGETS},
                validation_gain_spearman={
                    '50_to_full':rankcorr(pred[:,2],err[va,2]),
                    '50_to_25':rankcorr(pred[:,2]-pred[:,1],err[va,2]-err[va,1])})
        dump(ROOT/'jobs'/lane/'PROGRESS.json',dict(stage='fit',family=family,models_complete=len(models)))
        print('MODEL_FIT',lane,family,flush=True)
    dump(out/'SELECTION.json',dict(lane=lane,models=models,test_accessed=False,
        train_ids=tr.tolist(),validation_ids=va.tolist(),
        selection='Each family and objective is a prespecified arm. Ridge alpha selected by validation normalized target MSE; no best test arm selected.',
        cost_selection='Validation-only fixed penalty for mean RMSE + lambda calls/300; actual test costs reported.',
        objectives=dict(log_errors='log RMSE25,50,75',direct_gains='RMSE50, RMSE50-RMSE25, RMSE50-RMSE75; reconstruct nonnegative errors; no monotonicity constraint'),
        reused_exploratory_test=True,primary_targets=[192,232],diagnostic_target=165))
    seal(out,['SELECTION.json']);print('FIT_FROZEN',lane,flush=True)


def oracle(err,total_budget):
    c=np.asarray(CALLS); minimum=int(c.min()); extra=c-minimum
    limit=int(total_budget)-len(err)*minimum; assert limit>=0
    dp=np.full(limit+1,np.inf);dp[0]=0
    parents=np.full((len(err),limit+1),255,dtype=np.uint8)
    for i in range(len(err)):
        new=np.full_like(dp,np.inf)
        for j,cost in enumerate(extra):
            if cost>limit:continue
            cand=dp[:limit+1-cost]+err[i,j]; view=new[cost:]; better=cand<view
            view[better]=cand[better];parents[i,cost:][better]=j
        dp=new
    pos=int(np.argmin(dp));ix=np.empty(len(err),int)
    for i in range(len(err)-1,-1,-1):
        j=int(parents[i,pos]);assert j<4
        ix[i]=j;pos-=int(extra[j])
    assert pos==0 and int(c[ix].sum())<=total_budget
    return ix


def summary(err,ix):
    e=err[np.arange(len(err)),ix]
    return dict(mean_rmse8=float(e.mean()),pooled_rmse8=float(np.sqrt(np.mean(e**2))),
                p90_rmse8=float(np.quantile(e,.9)),p99_rmse8=float(np.quantile(e,.99)),
                mean_calls=float(np.asarray(CALLS)[ix].mean()),
                budget_histogram={str(b):int((ix==j).sum()) for j,b in enumerate(BUDGETS)})


def bootstrap(delta,tasks):
    means=np.array([delta[tasks==t].mean() for t in np.unique(tasks)])
    rng=np.random.default_rng(20261029)
    samples=means[rng.integers(len(means),size=(2000,len(means)))].mean(1)
    return dict(task_macro_mean=float(means.mean()),ci95=np.quantile(samples,[.025,.975]).tolist())


def random_control(err,ix,tasks):
    probabilities=np.bincount(ix,minlength=4)/len(ix)
    expected_per_state=err@probabilities
    chosen=err[np.arange(len(err)),ix]
    rng=np.random.default_rng(20261029)
    samples=[float(err[np.arange(len(err)),rng.permutation(ix)].mean()) for _ in range(500)]
    return dict(exact_expected_mean_rmse8=float(expected_per_state.mean()),
                permutation_interval95=np.quantile(samples,[.025,.975]).tolist(),
                delta_vs_expected_random=bootstrap(chosen-expected_per_state,tasks),
                scope='Offline exact same budget histogram; no random closed-loop rollout')


def task_preserving_random(err,ix,tasks):
    expected=np.empty(len(err))
    for task in np.unique(tasks):
        mask=tasks==task;prob=np.bincount(ix[mask],minlength=4)/int(mask.sum())
        expected[mask]=err[mask]@prob
    chosen=err[np.arange(len(err)),ix]
    return dict(exact_expected_mean_rmse8=float(expected.mean()),
                delta_vs_expected_random=bootstrap(chosen-expected,tasks),
                scope='Offline permutation within each task, preserving task-specific budget histograms; controls task-identity allocation')


def evaluate(lane):
    out=ROOT/'evaluation'/lane
    if checked(out):return
    assert checked(ROOT/'fit'/lane),'Selection must be frozen before test loading'
    frozen=read(ROOT/'fit'/lane/'SELECTION.json')
    rows,features,actions=load(lane,'test');err=errors(actions)
    tasks=np.array([r['task_index'] for r in rows]);c=np.asarray(CALLS)
    methods={};choices={};frontiers={}
    for j,b in enumerate(BUDGETS):methods['fixed'+str(b)]=summary(err,np.full(len(rows),j))
    for target in TARGETS:
        ix=oracle(err,target*len(rows));frontiers[str(target)]=summary(err,ix)
        choices['oracle_'+str(target)]=ix
    for name,m in sorted(frozen['models'].items()):
        x=features[m['family']]
        start=time.perf_counter();pred=reconstruct(predict(m['model'],x),m['objective'])
        cpu_ms=1000*(time.perf_counter()-start)/len(x)
        result=dict(family=m['family'],objective=m['objective'],cpu_batched_predict_ms_per_state=cpu_ms,
                    gain_spearman={'50_to_full':rankcorr(pred[:,2],err[:,2]),
                                   '50_to_25':rankcorr(pred[:,2]-pred[:,1],err[:,2]-err[:,1])},operating_points={})
        for target in TARGETS:
            ix=allocation(pred,m['operating_points'][str(target)]['penalty'])
            item=summary(err,ix)
            item.update(random_same_histogram=random_control(err,ix,tasks),
                random_within_task=task_preserving_random(err,ix,tasks),
                delta_vs_global50=bootstrap(err[np.arange(len(rows)),ix]-err[:,2],tasks),
                per_task={str(t):summary(err[tasks==t],ix[tasks==t]) for t in np.unique(tasks)})
            item['oracle_at_actual_cost']=summary(err,oracle(err,int(c[ix].sum())))
            result['operating_points'][str(target)]=item;choices[name+'_'+str(target)]=ix
        methods[name]=result
    dump(out/'RESULTS.json',dict(lane=lane,states=len(rows),tasks=len(np.unique(tasks)),
        episodes=len({r['episode_index'] for r in rows}),methods=methods,oracle_frontier=frontiers,
        selection_sha256=sha(ROOT/'fit'/lane/'SELECTION.json'),
        sr_measured=False,deployment_latency_measured=False,reused_exploratory_test=True,
        limitations=['Known tasks and reused episode offset400, not new blind validation',
                    'Layer calls exclude feature extraction and dispatch overhead',
                    'All prespecified arms reported; no test-selected winner',
                    'Full is fidelity reference, not guaranteed best success policy']))
    out.mkdir(parents=True,exist_ok=True)
    with (out/'CHOICES.npz').open('wb') as f:np.savez_compressed(f,**choices)
    seal(out,['RESULTS.json','CHOICES.npz'])
    print('EVALUATED',lane,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['fit','evaluate']);p.add_argument('lane',choices=['readout','functional'])
    args=p.parse_args();globals()[args.phase](args.lane)
