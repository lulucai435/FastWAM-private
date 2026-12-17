"""Update the existing zero-action-block world baseline to final original120 labels."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import csv,importlib.util
import numpy as np
from io_utils import ROOT,AUD,read,write,sha
spec=importlib.util.spec_from_file_location('oldfit',AUD/'initial_world_classifier_20261120_v1/fit_classifier.py');f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
rows=read(ROOT/'COHORT.json')['rows'];world=[];provenance={}
for r in rows:
 p=AUD/'initial_world_classifier_20261120_v1/features'/r['state_id'];rec=read(p/'COMPLETE.json')
 assert rec['scene_key']==r['scene_key'] and rec['input_file_sha256']==r['current']['sha256']
 assert rec['action_blocks']==0 and sha(p/'FEATURES.npz')==rec['features_sha256']
 with np.load(p/'FEATURES.npz') as d:world.append(d['world'].copy())
 provenance[str(p/'FEATURES.npz')]=rec['features_sha256']
x=f.normalize_world(np.stack(world));y=np.array([r['target'] for r in rows]);groups=np.array([r['group'] for r in rows]);tasks=np.array([r['task'] for r in rows]);out=[];pred=[]
for scope,ii in [('all120',np.arange(120)),('failed18',np.where(groups!='sufficient97')[0])]:
 for mode in ['scene','task']:
  ids=np.arange(len(ii)) if mode=='scene' else tasks[ii];scores={k:np.full(len(ii),np.nan) for k in ['world_pool0','world_pool0+task']}
  for group in np.unique(ids):
   tr=ii[ids!=group];te=ii[ids==group];loc=np.where(ids==group)[0]
   pc=f.fit_pca(x[tr],4);a=f.transform_pca(x[tr],pc);b=f.transform_pca(x[te],pc);v=sorted(set(tasks[tr]))
   for name in scores:
    aa=np.column_stack([a,f.one_hot(tasks[tr],v)]) if '+task' in name else a
    bb=np.column_stack([b,f.one_hot(tasks[te],v)]) if '+task' in name else b
    scores[name][loc]=f.predict_logistic(bb,f.fit_logistic(aa,y[tr]))
  for name,s in scores.items():
   pick=s>=.5
   out.append(dict(scope=scope,validation=mode,model=name,auc=f.metrics(y[ii],s)['roc_auc'],rescued_selected=int((pick&(groups[ii]=='rescued')).sum()),unrescued_selected=int((pick&(groups[ii]=='not_rescued')).sum()),sufficient_selected=int((pick&(groups[ii]=='sufficient97')).sum())))
   for j,i in enumerate(ii):pred.append(dict(scope=scope,validation=mode,model=name,task=tasks[i],scene=rows[i]['scene_id'],group=groups[i],score=float(s[j])))
  print('WORLD_BASELINE',scope,mode,flush=True)
write(ROOT/'results/WORLD_POOL_BASELINE.json',dict(comparisons=out,provenance=provenance,model='PCA4 + balancedL2logistic threshold0.5; final120 labels; extra action blocks0'))
with (ROOT/'results/WORLD_POOL_OOF.csv').open('w') as z:w=csv.DictWriter(z,fieldnames=pred[0]);w.writeheader();w.writerows(pred)
print(out)
