"""Heldout offline policy-fidelity comparisons, with compute and representation controls."""
import numpy as np
import torch
from experiment import *
from representations import *

def summarize(actions,indices):
    delta=actions[np.arange(len(actions)),indices,:8]-actions[:,0,:8]
    err=np.sqrt(np.mean(delta**2,axis=(1,2)))
    return dict(mean_rmse8=float(err.mean()),p90_rmse8=float(np.quantile(err,.9)),
        p99_rmse8=float(np.quantile(err,.99)),max_abs8=float(np.abs(delta).max()),
        mean_layer_calls=float(np.array([300,232,165,97])[indices].mean()),
        budget_histogram={str(b):int(np.sum(indices==j)) for j,b in enumerate(BUDGETS)})

def rankcorr(x,y):
    def ranks(z):
        order=np.argsort(z,kind='stable');s=z[order];r=np.empty(len(z),dtype=float)
        values,start,count=np.unique(s,return_index=True,return_counts=True)
        for a,c in zip(start,count):r[order[a:a+c]]=a+(c-1)/2
        return r
    x,y=ranks(x),ranks(y)
    if x.std()<1e-12 or y.std()<1e-12:return 0.
    return float(np.corrcoef(x,y)[0,1])

def task_bootstrap(values,tasks):
    labels=np.unique(tasks);means=np.array([np.mean(values[tasks==t]) for t in labels])
    rng=np.random.default_rng(20261027);boot=means[rng.integers(len(means),size=(2000,len(means)))].mean(1)
    return dict(task_macro_mean=float(means.mean()),task_bootstrap_ci95=np.quantile(boot,[.025,.975]).tolist())

def main():
    out=ROOT/'evaluation'
    if checked(out):return
    assert checked(ROOT/'fit');out.mkdir(exist_ok=True)
    rows,a=load_arrays('test');artifact=read(ROOT/'fit/SELECTION.json');x=feature_families(a)
    err=np.column_stack([np.zeros(len(rows)),errors(a['actions'])]);methods={}
    tasks=np.array([s['task_index'] for s in rows]);all_indices={}
    for j,b in enumerate(BUDGETS):
        ix=np.full(len(rows),j);all_indices[f'fixed{b}']=ix;methods[f'fixed{b}']=summarize(a['actions'],ix)
    for family,features in x.items():
        spec=artifact['models'][family];pred=risk_predictions(spec['fit'],features)
        ix=allocation(pred,spec['allocation']['penalty']);all_indices[family]=ix
        result=summarize(a['actions'],ix)
        result['test_log_mse']=float(np.mean((np.log(np.maximum(pred[:,1:],1e-8))-np.log(np.maximum(err[:,1:],1e-8)))**2))
        result['gain25_vs75_spearman']=rankcorr(pred[:,3]**2-pred[:,1]**2,err[:,3]**2-err[:,1]**2)
        result['rmse_delta_vs_fixed50']=task_bootstrap(err[np.arange(len(rows)),ix]-err[:,2],tasks)
        rng=np.random.default_rng(20261027);random_means=[]
        for _ in range(500):random_means.append(float(err[np.arange(len(rows)),rng.permutation(ix)].mean()))
        result['same_histogram_random']=dict(mean_rmse8=float(np.mean(random_means)),
            randomization_interval95=np.quantile(random_means,[.025,.975]).tolist(),
            kind='Offline same-state counterfactual lookup; NOT closed-loop randomized rollout')
        result['per_task']={str(t):summarize(a['actions'][tasks==t],ix[tasks==t]) for t in np.unique(tasks)}
        methods[family]=result
    controls={}
    target=a['actions'][:,0,:8].mean(1)
    for kind,b in [('bsf',3),('sae',1)]:
        spec=artifact['patch_features'][kind];rep=load_rep(SITES[-1],kind,'cuda')
        z=rep.codes(torch.as_tensor(a['targets'][:,0],device='cuda')).cpu().numpy().reshape(len(rows),32,96//b,b)
        controls[kind]=[]
        for group in spec['selected']:
            f=spec['groups'][group]['fit'];v=np.concatenate([z[:,:,group].mean(1),z[:,:,group].std(1)],axis=1)
            controls[kind].append(dict(group=group,heldout_control_r2=r2(target,ridge_predict(f,v))))
    bridge={}
    dev_rows,dev=load_arrays('development')
    if 'compiled_actions' in dev:
        for j,b in enumerate(BUDGETS):
            delta=dev['actions'][:,j,:8]-dev['compiled_actions'][:,j,:8]
            e=np.sqrt(np.mean(delta**2,axis=(1,2)))
            bridge[str(b)]=dict(mean_rmse8=float(e.mean()),p99_rmse8=float(np.quantile(e,.99)))
    result=dict(states=len(rows),tasks=len(set(tasks.tolist())),episodes=len({s['episode_index'] for s in rows}),
        methods=methods,heldout_control_decoding=controls,eager_vs_archived_compiled_bridge=bridge,
        selection_sha256=sha(ROOT/'fit/SELECTION.json'),sr_measured=False,latency_measured=False,
        caveat='Only eager diagnostic action fidelity; actual heldout mean costs can differ from validation target165')
    dump(out/'RESULTS.json',result)
    save_npz(out/'CHOICES.npz',**all_indices)
    seal(out,['RESULTS.json','CHOICES.npz']);print('HELDOUT_EVALUATION_COMPLETE',flush=True)

if __name__=='__main__':main()
