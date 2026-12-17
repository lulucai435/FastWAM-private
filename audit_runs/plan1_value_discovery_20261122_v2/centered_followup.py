"""Exploratory follow-up: remove training-task feature offsets before PCA."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import numpy as np,csv
from io_utils import ROOT,read,write,sha
from analyze_clean_v2 import fit,stats,auc
rows=read(ROOT/'COHORT.json')['rows'];xs={k:[] for k in ['motion30','residual33','attention30','world_read30']}
for r in rows:
 p=ROOT/'features'/r['state_id'];rec=read(p/'COMPLETE.json');assert sha(p/'DATA.npz')==rec['files'][str(p/'DATA.npz')]
 with np.load(p/'DATA.npz') as d:
  xs['motion30'].append(stats(d['first_clean']));xs['residual33'].append(d['early_prefix33'].ravel());xs['attention30'].append(d['early_attention'].ravel())
  w=d['early_world_read'].astype(float);w/=np.maximum(np.linalg.norm(w,axis=-1,keepdims=True),1e-12);xs['world_read30'].append(w.ravel())
xs={k:np.array(v) for k,v in xs.items()};y=np.array([r['target'] for r in rows]);tasks=np.array([r['task'] for r in rows]);groups=np.array([r['group'] for r in rows]);families={k:[k] for k in xs};families['early_joint33']=list(xs)
results=[];oof=[]
for mode in ['scene','task']:
 ids=np.arange(120) if mode=='scene' else tasks
 scores={k+suffix:np.full(120,np.nan) for k in families for suffix in ['', '+task']}
 for fold in np.unique(ids):
  tr=np.where(ids!=fold)[0];te=np.where(ids==fold)[0];pc={};vocab=sorted(set(tasks[tr]))
  for k,x in xs.items():
   centers={t:x[tr[tasks[tr]==t]].mean(0) for t in vocab};fallback=x[tr].mean(0)
   a=np.stack([x[i]-centers[tasks[i]] for i in tr]);b=np.stack([x[i]-centers.get(tasks[i],fallback) for i in te])
   s=fit.fit_pca(a,4);pc[k]=(fit.transform_pca(a,s),fit.transform_pca(b,s))
  for k,parts in families.items():
   a=np.column_stack([pc[j][0] for j in parts]);b=np.column_stack([pc[j][1] for j in parts])
   for suffix in ['', '+task']:
    aa=np.column_stack([a,fit.one_hot(tasks[tr],vocab)]) if suffix else a
    bb=np.column_stack([b,fit.one_hot(tasks[te],vocab)]) if suffix else b
    scores[k+suffix][te]=fit.predict_logistic(bb,fit.fit_logistic(aa,y[tr]))
 for k,s in scores.items():
  picked=s>=.5;result=dict(validation=mode,model=k,auc=auc(y,s),rescued_selected=int((picked&(groups=='rescued')).sum()),unrescued_selected=int((picked&(groups=='not_rescued')).sum()),sufficient_selected=int((picked&(groups=='sufficient97')).sum()))
  results.append(result)
  for i,r in enumerate(rows):oof.append(dict(validation=mode,model=k,task=r['task'],scene=r['scene_id'],group=r['group'],score=float(s[i]),selected=bool(picked[i])))
 print('CENTERED',mode,flush=True)
write(ROOT/'results/CENTERED_FOLLOWUP.json',dict(protocol='After observing task dependence, remove per-task training means before training-only PCA4. Unseen task uses overall training mean. Fixed L2 classifier and threshold0.5; no parameter tuning. Exploratory same-cohort follow-up, not independent confirmation.',comparisons=results))
with (ROOT/'results/CENTERED_OOF.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=oof[0]);w.writeheader();w.writerows(oof)
print(results)
