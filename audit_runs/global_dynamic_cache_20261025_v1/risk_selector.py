"""One frozen task-independent selector; only development data fits parameters."""
import sys
import numpy as np
from common import ROOT,PRIOR,BUDGETS,TOLERANCES,read,dump,sha,checked,seal
sys.path.append(str(PRIOR))
from budget_selectors import ridge_fit,ridge_predict,isotonic_fit,isotonic_predict


def predict_log(model,x):
    if model['kind']=='ridge':return ridge_predict(model['fit'],x)
    z=x[:,-1]*model['direction']
    return np.column_stack([isotonic_predict(f,z) for f in model['fits']])


class Selector:
    def __init__(self,artifact):
        self.artifact=artifact;self.model=artifact['model']
        self.costs=np.asarray(artifact['layer_calls'])

    def risks(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim==1:x=x[None]
        y=np.exp(np.clip(predict_log(self.model,x)+self.model['log_margin'],-30,20))
        return np.column_stack([np.zeros(len(x)),y])

    def batch(self,x,tolerance):
        risk=self.risks(x)
        ix=np.argmin(np.where(risk<=tolerance,self.costs[None],np.inf),axis=1)
        return np.asarray(BUDGETS)[ix]

    def __call__(self,x,tolerance):return int(self.batch(x,tolerance)[0])


def main():
    from online_runtime import FEATURE_NAMES
    job=ROOT/'jobs/development'
    assert checked(job/'inputs') and checked(job/'budget_0')
    records=read(job/'inputs/INPUTS.json');feat=np.load(job/'budget_0/features.npy')
    actions=[]
    for b in BUDGETS:
        p=job/f'budget_{b}';assert checked(p)
        with np.load(p/'sweep.npz') as x:actions.append(x['actions'].astype(float))
    actions=np.stack(actions,axis=1)
    err=np.sqrt(np.mean((actions[:,:,:8]-actions[:,0:1,:8])**2,axis=(2,3)))
    train=np.array([i for i,s in enumerate(records) if s['split']=='train'])
    val=np.array([i for i,s in enumerate(records) if s['split']=='validation'])
    assert set(records[i]['episode_index'] for i in train).isdisjoint(records[i]['episode_index'] for i in val)
    y=np.log(np.maximum(err[:,1:],1e-8));trials=[]
    for direction in (1,-1):
        fits=[isotonic_fit(direction*feat[train,-1],y[train,j]) for j in range(y.shape[1])]
        model=dict(kind='isotonic',direction=direction,fits=fits)
        loss=float(np.mean((predict_log(model,feat[val])-y[val])**2))
        trials.append((loss,model))
    for alpha in read(ROOT/'PROTOCOL.json')['ridge_alphas']:
        model=dict(kind='ridge',fit=ridge_fit(feat[train],y[train],alpha))
        loss=float(np.mean((predict_log(model,feat[val])-y[val])**2));trials.append((loss,model))
    loss,model=min(trials,key=lambda p:p[0])
    model['log_margin']=np.maximum(0,np.quantile(y[val]-predict_log(model,feat[val]),.9,axis=0)).tolist()
    calls=[300-read(ROOT/'SCHEDULES.json')['budgets'][str(b)]['skipped'] for b in BUDGETS]
    result=dict(model=model,validation_log_mse=loss,feature_names=list(FEATURE_NAMES),budgets=list(BUDGETS),
        layer_calls=calls,train_ids=train.tolist(),validation_ids=val.tolist(),tasks=list(range(12)),
        similarity_sha256=sha(ROOT/'similarity.npy'),schedules_sha256=sha(ROOT/'SCHEDULES.json'),
        feature_origin='Compiled common prefix, not eager diagnostic or post-action features',
        model_comparison=[dict(kind=m['kind'],alpha=m.get('fit',{}).get('alpha'),direction=m.get('direction'),validation_log_mse=v) for v,m in trials])
    selector=Selector(result)
    result['validation_budget_histograms']={str(t):{str(b):int(np.sum(selector.batch(feat[val],t)==b)) for b in BUDGETS} for t in TOLERANCES}
    out=ROOT/'selector';out.mkdir(exist_ok=True)
    dump(out/'SELECTOR.json',result)
    np.savez(out/'development_errors.npz',rmse8=err,train_ids=train,validation_ids=val)
    seal(out,['SELECTOR.json','development_errors.npz'],test_used=False)
    print('SELECTOR_FROZEN',model['kind'],loss,flush=True)


if __name__=='__main__':main()
