"""Fit train-only feature dictionaries; freeze validation choices before test."""
import numpy as np
import torch
from experiment import *
from representations import *

def main():
    out=ROOT/'fit'
    if checked(out):return
    out.mkdir(exist_ok=True);torch.set_num_threads(8)
    rows,a=load_arrays('development')
    tr=np.array([i for i,s in enumerate(rows) if s['split']=='train'])
    va=np.array([i for i,s in enumerate(rows) if s['split']=='validation'])
    assert set(rows[i]['episode_index'] for i in tr).isdisjoint(rows[i]['episode_index'] for i in va)
    for site in SITES:
        x=site_tokens(a,site)
        for kind in ('pca','sae','bsf'):fit_representation(site,kind,x[tr],x[va])
    features=feature_families(a);y=np.log(np.maximum(errors(a['actions']),1e-8));models={}
    for family,x in features.items():
        m,loss=select_ridge(x,y,tr,va)
        models[family]=dict(fit=m,validation_log_mse=loss,features=x.shape[1],
            allocation=calibrate_penalty(risk_predictions(m,x[va])))
    # Control decoding determines fixed feature sets; no test labels are examined.
    target=a['actions'][:,0,:8].mean(1);patch={}
    for kind,b in [('bsf',3),('sae',1)]:
        rep=load_rep(SITES[-1],kind,'cuda')
        z=rep.codes(torch.as_tensor(a['targets'][:,0],device='cuda')).cpu().numpy().reshape(len(rows),32,96//b,b)
        selected=[];group_models=[]
        for group in range(96//b):
            x=np.concatenate([z[:,:,group].mean(1),z[:,:,group].std(1)],axis=1)
            m,loss=select_ridge(x,target,tr,va);score=r2(target[va],ridge_predict(m,x[va]))
            group_models.append(dict(group=group,fit=m,validation_r2=score))
        chosen=sorted(group_models,key=lambda v:(-v['validation_r2'],v['group']))[:12//b]
        patch[kind]=dict(selected=[v['group'] for v in chosen],groups=group_models,
            criterion='Validation mean R2 of predicting mean first8 Full actions; correlation only until intervention',
            feature_names_assigned=False)
    artifact=dict(models=models,patch_features=patch,train_states=len(tr),validation_states=len(va),
        train_episodes=sorted({rows[i]['episode_index'] for i in tr}),validation_episodes=sorted({rows[i]['episode_index'] for i in va}),
        test_accessed=False,code_manifest_sha256=sha(ROOT/'MANIFEST.json'),
        representations={str(p/'COMPLETE.json'):sha(p/'COMPLETE.json') for p in (out/'models').iterdir()})
    dump(out/'SELECTION.json',artifact);seal(out,['SELECTION.json'],test_accessed=False)
    print('FIT_FROZEN', {k:v['validation_log_mse'] for k,v in models.items()},flush=True)

if __name__=='__main__':main()
