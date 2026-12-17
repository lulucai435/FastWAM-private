"""Train/validation-frozen routers and exact retrospective compute-matched oracles."""
import argparse
import time
import numpy as np
from experiment import *

def load(lane,group):
    rows=records(lane,group);values={}
    for s in rows:
        p=state_dir(lane,group,s['id']);assert checked(p)
        assert read(p/'COMPLETE.json')['input_sha256']==s['observation_sha256']
        with np.load(p/'arrays.npz') as a:
            for k in a.files:values.setdefault(k,[]).append(a[k])
    return rows,{k:np.stack(v) for k,v in values.items()}

def errors(actions,reference):return np.sqrt(np.mean((actions[:,:,:8]-reference[:,None,:8])**2,axis=(2,3)))
def costs(scheme):return np.array(read(ROOT/f'SCHEDULES_{scheme}.json')['calls'],dtype=int)

def ridge_fit(x,y,alpha):
    mean=x.mean(0);scale=x.std(0);scale=np.where(scale>1e-8,scale,1.)
    z=(x-mean)/scale;center=y.mean(0)
    if x.shape[1]>len(x):coef=z.T@np.linalg.solve(z@z.T+alpha*np.eye(len(z)),y-center)
    else:coef=np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]),z.T@(y-center))
    return dict(mean=mean.tolist(),scale=scale.tolist(),center=center.tolist(),coef=coef.tolist(),alpha=alpha)
def predict(m,x):return ((x-np.array(m['mean']))/np.array(m['scale']))@np.array(m['coef'])+np.array(m['center'])

def features(lane,a,train=None,transform=None):
    p=a['normal_probe19'].astype(float);result={'probe19':('normal',p)}
    if lane=='world':
        world=a['world'].astype(float)
        if transform is None:
            mean=world[train].mean(0);scale=world[train].std(0);scale=np.where(scale>1e-8,scale,1.)
            _,_,vt=np.linalg.svd((world[train]-mean)/scale,full_matrices=False)
            transform=dict(mean=mean.tolist(),scale=scale.tolist(),basis=vt[:32].T.tolist())
        z=((world-transform['mean'])/transform['scale'])@np.array(transform['basis'])
        prop=a['proprio'].astype(float)
        result.update(world_only=('normal',z),proprio_only=('normal',prop),world_proprio=('normal',np.c_[z,prop]),world_fusion=('normal',np.c_[p,z,prop]))
    elif lane=='sensitivity':
        assert checked(ROOT/'calibration')
        gain=np.array(read(ROOT/'calibration/GAINS.json')['median'])[:,None,:]
        raw=a['normal_drift'].astype(float)
        unweighted=np.sqrt((raw**2).sum(-1)).reshape(len(p),-1)
        weighted=np.sqrt(((raw*gain)**2).sum(-1)).reshape(len(p),-1)
        result.update(drift_unweighted=('normal',np.c_[p,unweighted]),drift_groupwise=('normal',np.c_[p,raw.reshape(len(p),-1)]),sensitivity_weighted=('normal',np.c_[p,weighted]))
    else:
        result.update(early2_probe=('early2',a['early2_probe19'].astype(float)),early2_action=('early2',a['early2_features'].astype(float)),
            early2_fusion=('early2',np.c_[a['early2_probe19'],a['early2_features']]),midpoint=('midpoint',np.c_[p,a['midpoint_probe19']]))
    return result,transform

def allocate(pred,c,penalty):return (pred+penalty*c[None]/300).argmin(1)
def risk(m,x,scheme):
    y=np.exp(np.clip(predict(m,x),-30,5))
    if scheme!='midpoint':y[:,0]=0
    return y

def fit(lane):
    out=ROOT/'fit'/lane
    if checked(out):return
    rows,a=load(lane,'development');tr=np.array([i for i,s in enumerate(rows) if s['split']=='train']);va=np.array([i for i,s in enumerate(rows) if s['split']=='validation'])
    assert not {rows[i]['episode_index'] for i in tr}&{rows[i]['episode_index'] for i in va}
    fs,transform=features(lane,a,tr);models={}
    for name,(scheme,x) in fs.items():
        err=errors(a[f'{scheme}_actions'],a['reference']);y=np.log(np.maximum(err,1e-8));trials=[]
        for alpha in (.1,1.,10.,100.):
            m=ridge_fit(x[tr],y[tr],alpha);loss=float(((predict(m,x[va])-y[va])**2).mean());trials.append((loss,alpha,m))
        loss,alpha,m=min(trials,key=lambda v:(v[0],v[1]));pred=risk(m,x[va],scheme);c=costs(scheme)
        operating_points={}
        for target in (165,192,232):
            search=[]
            for penalty in np.r_[0.,np.logspace(-7,1,241)]:
                ix=allocate(pred,c,penalty);avg=float(c[ix].mean());search.append((abs(avg-target),float(penalty),avg))
            _,penalty,avg=min(search);operating_points[str(target)]=dict(penalty=penalty,validation_calls=avg)
        models[name]=dict(scheme=scheme,model=m,penalty=operating_points['165']['penalty'],validation_calls=operating_points['165']['validation_calls'],operating_points=operating_points,validation_log_mse=loss)
    dump(out/'SELECTION.json',dict(models=models,transform=transform,train_ids=tr.tolist(),validation_ids=va.tolist(),test_accessed=False))
    seal(out,['SELECTION.json']);print('FIT_FROZEN',lane,flush=True)

def oracle(err,c,total_budget):
    """Exact multiple-choice integer DP; retrospective labels never enter a router."""
    n,k=err.shape;minimum=int(c.min());limit=int(total_budget)-n*minimum;assert limit>=0
    original_costs=c;c=c-minimum
    dp=np.full(limit+1,np.inf);dp[0]=0.;parents=np.full((n,limit+1),255,dtype=np.uint8)
    for i in range(n):
        new=np.full_like(dp,np.inf)
        for j,cost in enumerate(c):
            if cost>limit:continue
            candidate=dp[:limit+1-cost]+err[i,j];view=new[cost:];better=candidate<view
            view[better]=candidate[better];parents[i,cost:][better]=j
        dp=new
    position=int(np.argmin(dp));total=position;ix=np.zeros(n,dtype=int)
    for i in range(n-1,-1,-1):
        j=int(parents[i,position]);assert j<k
        ix[i]=j;position-=int(c[j])
    assert position==0 and int(original_costs[ix].sum())==total+n*minimum
    return ix

def summary(err,c,ix):
    e=err[np.arange(len(err)),ix]
    return dict(mean_rmse8=float(e.mean()),pooled_rmse8=float(np.sqrt(np.mean(e**2))),p90_rmse8=float(np.quantile(e,.9)),p99_rmse8=float(np.quantile(e,.99)),
        mean_calls=float(c[ix].mean()),budget_histogram={str(b):int((ix==j).sum()) for j,b in enumerate(BUDGETS)})

def random_control(err,c,ix):
    rng=np.random.default_rng(20261028);samples=[]
    for _ in range(500):samples.append(float(err[np.arange(len(err)),rng.permutation(ix)].mean()))
    return dict(mean_rmse8=float(np.mean(samples)),interval95=np.quantile(samples,[.025,.975]).tolist(),permutations=500,
        scope='Offline allocation, exact same budget histogram; no random closed-loop rollout')

def bootstrap(delta,tasks):
    labels=np.unique(tasks);values=np.array([delta[tasks==t].mean() for t in labels]);rng=np.random.default_rng(20261028)
    boot=values[rng.integers(len(values),size=(2000,len(values)))].mean(1)
    return dict(task_macro_mean=float(values.mean()),ci95=np.quantile(boot,[.025,.975]).tolist())

def evaluate(lane):
    out=ROOT/'evaluation'/lane
    if checked(out):return
    assert checked(ROOT/'fit'/lane);rows,a=load(lane,'test');frozen=read(ROOT/'fit'/lane/'SELECTION.json')
    start=time.perf_counter();fs,_=features(lane,a,transform=frozen['transform']);feature_cpu_ms=(time.perf_counter()-start)*1000/len(rows)
    tasks=np.array([s['task_index'] for s in rows]);normal_err=errors(a['normal_actions'],a['reference']);normal_cost=costs('normal')
    base=normal_err[:,BUDGETS.index(50)];methods={};choices={}
    for j,b in enumerate(BUDGETS):methods[f'fixed{b}']=summary(normal_err,normal_cost,np.full(len(rows),j))
    schemes=sorted({v[0] for v in fs.values()});oracles={};frontiers={}
    for scheme in schemes:
        err=errors(a[f'{scheme}_actions'],a['reference']);c=costs(scheme)
        if len(rows)*c.min()<=165*len(rows):
            ix=oracle(err,c,165*len(rows));oracles[scheme]=summary(err,c,ix);choices[f'oracle_{scheme}']=ix
        frontiers[scheme]={}
        for target in (165,192,232):
            frontiers[scheme][str(target)]={}
            for objective,e in [('mean_rmse',err),('pooled_mse',err**2)]:
                ix=oracle(e,c,target*len(rows));frontiers[scheme][str(target)][objective]=summary(err,c,ix)
    for name,(scheme,x) in fs.items():
        m=frozen['models'][name];assert scheme==m['scheme']
        err=errors(a[f'{scheme}_actions'],a['reference']);c=costs(scheme)
        # A single planning call, including Python/NumPy decision overhead.
        start=time.perf_counter();ix=[]
        for row in x:ix.append(int(allocate(risk(m['model'],row[None],scheme),c,m['penalty'])[0]))
        router_ms=(time.perf_counter()-start)*1000/len(x);ix=np.array(ix)
        result=summary(err,c,ix);result.update(scheme=scheme,cpu_router_ms=router_ms,random_same_histogram=random_control(err,c,ix),
            rmse_delta_vs_global50=bootstrap(err[np.arange(len(rows)),ix]-base,tasks),
            per_task={str(t):summary(err[tasks==t],c,ix[tasks==t]) for t in np.unique(tasks)})
        optimal=oracle(err,c,int(c[ix].sum()));result['oracle_at_actual_calls']=summary(err,c,optimal)
        result['additional_operating_points']={}
        for target in (192,232):
            other=allocate(risk(m['model'],x,scheme),c,m['operating_points'][str(target)]['penalty'])
            result['additional_operating_points'][str(target)]=dict(**summary(err,c,other),random_same_histogram=random_control(err,c,other))
        # Batch compute constraint uses predictions only, but is explicitly not online.
        if len(rows)*c.min()<=165*len(rows):
            batch=oracle(risk(m['model'],x,scheme),c,165*len(rows))
            result['retrospective_batch_prediction_165']=summary(err,c,batch)
        methods[name]=result;choices[name]=ix
    report=dict(lane=lane,states=len(rows),episodes=len({s['episode_index'] for s in rows}),tasks=len(np.unique(tasks)),
        methods=methods,oracle_at165=oracles,oracle_frontier=frontiers,feature_transform_cpu_ms_per_state=feature_cpu_ms,
        diagnostic_feature_ms={k:float(v.mean()) for k,v in a.items() if k.endswith('_ms')},
        sr_measured=False,deployment_latency_measured=False,notes='Eager same-input RMSE; online penalties frozen on validation. Oracle and batch allocation use a retrospective batch, never deployed. Compare actual calls; feature/selector overhead additional.')
    dump(out/'RESULTS.json',report);save_npz(out/'CHOICES.npz',**choices);seal(out,['RESULTS.json','CHOICES.npz'])
    print('EVALUATED',lane,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['fit','evaluate']);p.add_argument('lane',choices=LANES);a=p.parse_args();globals()[a.phase](a.lane)
