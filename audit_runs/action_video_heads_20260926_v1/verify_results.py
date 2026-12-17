"""Independent CPU audit of saved tensors and intervention actions; no GPU replay."""
import hashlib,json,csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results_v1'
def read(p): return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist())+'\n')
def errors(a,b):
 d=np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64)
 assert d.shape==(32,7) and np.isfinite(d).all()
 return dict(rmse=float(np.sqrt(np.mean(d*d))),max=float(np.abs(d).max()),k4=float(np.sqrt(np.mean(d[:4]**2))))
def dist(a):
 a=np.asarray(a,dtype=float)
 return dict(mean=float(a.mean()),median=float(np.median(a)),min=float(a.min()),max=float(a.max()),p90=float(np.quantile(a,.9)))

runtime=read(OUT/'runtime.json'); done=read(OUT/'RAW_COMPLETE.json'); cat=read(OUT/'INPUTS.json'); inv=read(OUT/'PROFILE_COMPLETE.json')
manifest=read(ROOT/'frozen_v1/MANIFEST.json')
assert runtime['harness_sha256']==sha(ROOT/'frozen_v1/MANIFEST.json')
for row in manifest['files']: assert sha(ROOT/'frozen_v1'/row['path'])==row['sha256'],row['path']
assert cat==read(ROOT/'frozen_v1/INPUTS.json')
assert done['runtime_sha256']==sha(OUT/'runtime.json')
assert done['states']==len(inv['states'])==len(cat['states'])==108
assert len({tuple(s['key'][:2]) for s in cat['states']})==12
assert len({tuple(s['key'][:3]) for s in cat['states']})==36
assert runtime['environments']==runtime['training_steps']==0
source=Path(runtime['source']); source_manifest=read(source/'SOURCE_MANIFEST.json')
assert hashlib.sha256(json.dumps(source_manifest['files'],sort_keys=True).encode()).hexdigest()==runtime['source_sha256']
for row in source_manifest['files']:assert sha(source/row['path'])==row['sha256']
# Source and hook inspection establishes the recorded Q/K token route. Tensor archives establish coverage.
L,H,D=runtime['layers'],runtime['heads'],runtime['head_dim']; nv=runtime['grid']['height']*runtime['grid']['width']
assert inv['layers']==L and inv['heads']==H
x=[]; by_pos=[]; spatial=[]; baselines={}; control=defaultdict(list); selected=read(OUT/'SELECTION.json')['selected']; reps=[]
for state,row in zip(cat['states'],inv['states']):
 assert state['id']==row['id'] and state['key']==row['key']
 assert sha(state['file'])==state['observation_sha256'] and sha(OUT/row['file'])==row['sha256']
 with np.load(OUT/row['file'],allow_pickle=False) as a:
  data=a['descriptors']; names=a['names'].tolist(); cols={n:i for i,n in enumerate(names)}
  assert data.shape==(10,L,H,32,len(names)) and len(names)==23 and np.isfinite(data).all()
  assert a['maps'].shape==(10,L,H,nv) and np.isfinite(a['maps']).all()
  assert (data>=-1e-6).all() and (data<=1+2e-6).all()
  assert np.allclose(data[...,cols['video_mass']]+data[...,cols['action_mass']],1,atol=2e-6)
  assert np.allclose(data[...,cols['camera0_mass']]+data[...,cols['camera1_mass']],data[...,cols['video_mass']],atol=2e-6)
  for c in range(2):
   assert np.allclose(sum(data[...,cols[f'camera{c}_quadrant{q}_mass']] for q in range(4)),data[...,cols[f'camera{c}_mass']],atol=2e-6)
  video=data[...,0]; valid=video>1e-30
  assert np.allclose((data[...,cols['camera0_fraction']]+data[...,cols['camera1_fraction']])[valid],1,atol=2e-6)
  assert np.array_equal(a['eager'],a['profiled'])
  saved=np.asarray(state['expected']['normalized_action'],dtype=np.float32)
  assert np.array_equal(a['compiled'],saved)
  assert np.array_equal(a['timesteps'],np.asarray(state['expected']['timesteps']))
  baselines[state['id']]={'eager':a['eager'].copy(),'compiled':a['compiled'].copy()}
  for label,aa,bb in [('observer_vs_eager',a['profiled'],a['eager']),('eager_vs_compiled',a['eager'],a['compiled']),('compiled_vs_saved',a['compiled'],saved)]:
   for k,v in errors(aa,bb).items():
    assert abs(v-row['numerics'][label+'_'+k])<1e-12
    control[label+'_'+k].append(v)
  # Repeated compiled action was not archived separately; its zero drift is recorded by the frozen runner.
  assert all(row['numerics']['compiled_repeat_'+k]==0 for k in ('rmse','max','k4'))
  x.append(data.astype(np.float64).mean(3)); by_pos.append(data.astype(np.float64).mean(0)); spatial.append(a['maps'].astype(np.float64).mean(0))
  for h in selected:
   t=data[:,h['layer'],h['head']].astype(np.float64)
   reps.append(dict(id=state['id'],key=state['key'],layer=h['layer'],head=h['head'],mean=t.mean((0,1)).tolist(),
    position_mean=t.mean(0).tolist(),step_mean=t.mean(1).tolist(),
    negligible_video_fraction=float((t[...,0]<=1e-30).mean()),
    entropy_given_valid_video=float(t[...,cols['video_entropy']][t[...,0]>1e-30].mean()) if (t[...,0]>1e-30).any() else None))
 if (state['id']+1)%18==0: print('VERIFIED_PROFILES',state['id']+1,flush=True)
x=np.stack(x)
aggregate_comparison={}
with np.load(OUT/'HEAD_DESCRIPTORS.npz') as a:
 for k,expected in [('mean',x.mean((0,1))),('std',x.std((0,1))),('by_step',x.mean(0)),('by_position',np.mean(by_pos,axis=0)),('spatial',np.mean(spatial,axis=0))]:
  diff=float(np.max(np.abs(a[k]-expected)))
  aggregate_comparison[k]=dict(max_absolute_difference=diff,comparison='FP32 runner vs independent FP64')
  print('AGGREGATE_COMPARISON',k,diff,flush=True)
  # Worst-case summation-scale bound: runner reduces up to S*T FP32 terms.
  # A nearly constant feature can have a spurious nonzero FP32 standard deviation.
  assert diff < np.finfo(np.float32).eps*(x.shape[0]*x.shape[1]+32), (k,diff)
# Independent float64 moment and rank calculations from every raw state.
stored=read(OUT/'STABILITY.json'); verification={}
grouped={}
for axis,n in [('task',2),('episode',3)]:
 keys=sorted({tuple(s['key'][:n]) for s in cat['states']})
 grouped[axis]=np.stack([x[[i for i,s in enumerate(cat['states']) if tuple(s['key'][:n])==k]].mean((0,1)) for k in keys])
grouped.update(planning_state=x.mean(1),denoising_step=x.mean(0),state_step=x.reshape(-1,L,H,len(names)))
for axis,vals in grouped.items():
 within=vals.var(0).mean((0,1)); between=vals.mean(0).var(1).mean(0)
 assert np.allclose(within,stored['stability'][axis]['intra'],atol=1e-7,rtol=2e-4)
 assert np.allclose(between,stored['stability'][axis]['inter_within_layer'],atol=1e-7,rtol=2e-4)
 ranks={}
 for name in ('video_mass','camera0_fraction','video_entropy'):
  f=cols[name]; r=rankdata(vals[...,f],axis=-1); other=rankdata((vals[...,f].sum(0)[None]-vals[...,f])/(len(vals)-1),axis=-1)
  r-=r.mean(-1,keepdims=True); other-=other.mean(-1,keepdims=True)
  den=np.linalg.norm(r,axis=-1)*np.linalg.norm(other,axis=-1); good=den>0
  rho=(r*other).sum(-1)[good]/den[good]; ranks[name]=dist(rho)
  # Minor tied near-saturated float32 masses can change ranks; quantify, do not require bit equality.
  ranks[name]['runner_median']=stored['stability'][axis]['rank_stability'][name]['median']
 verification[axis]=dict(intra=within.tolist(),inter_within_layer=between.tolist(),intra_over_inter=(within/between).tolist(),ranks=ranks)
# Verify the exact selected high/low pairs and held-out gates independently.
selection=read(OUT/'SELECTION.json'); gate_rows=[]
for s in selection['considered']:
 assert s['discovery_gate'] and s['validation_gate']
 l,lo,hi,f=s['layer'],s['low'],s['high'],cols[s['feature']]
 result=dict(feature=s['feature'],layer=l,low=lo,high=hi)
 for phase in ('discovery','validation'):
  y=x[[i for i,t in enumerate(cat['states']) if t['phase']==phase],...,f].reshape(-1,L,H)
  v=y[:,l]; mean=v.mean(0); ratio=v.var(0).mean()/mean.var(); ranks=rankdata(v,axis=1)/H
  rate=min((ranks[:,lo]<=.25).mean(),(ranks[:,hi]>=.75).mean()); gap=mean[hi]-mean[lo]
  assert gap>=.15 and ratio<=.25 and rate>=.8
  result[phase]=dict(gap=float(gap),ratio=float(ratio),rank_rate=float(rate))
 gate_rows.append(result)
inter=read(OUT/'INTERVENTIONS.json'); assert inter['selected']==selected and inter['status']=='performed'
ids=[]
for task in sorted({tuple(s['key'][:2]) for s in cat['states']}):
 group=[s for s in cat['states'] if tuple(s['key'][:2])==task and s['key'][2]==2]
 ids.extend([group[0]['id'],group[-1]['id']])
expected={(i,h['layer'],h['head'],mode,cam) for i in ids for h in selected for mode,cam in [('sham',None),('video',None),('camera',0),('camera',1)]}
found=set(); groups=defaultdict(list); taskgroups=defaultdict(list); observations={}; max_location={}
for row in inter['rows']:
 s=row['intervention']; identity=(row['state_id'],s['layer'],s['head'],s['mode'],s.get('camera'))
 assert identity not in found and identity in expected; found.add(identity)
 assert row['key']==cat['states'][row['state_id']]['key']
 for comparator in ('eager','compiled'):
  err=errors(row['action'],baselines[row['state_id']][comparator])
  assert all(abs(err[k]-row['vs_'+comparator][k])<1e-12 for k in err)
 key=identity[1:]; groups[key].append(row); taskgroups[(tuple(row['key'][:2]),key)].append(row)
 observations[identity]=row
 if s['mode']=='sham':assert np.array_equal(row['action'],baselines[row['state_id']]['eager'])
assert found==expected and len(found)==576==done['intervention_rows']
assert runtime['action_calls']==3+4*len(x)+len(found) and runtime['action_nfe']==10*runtime['action_calls']
effects=[]
for key,rows in groups.items():
 item=dict(layer=key[0],head=key[1],mode=key[2],camera=key[3])
 item['eager']={k:dist([r['vs_eager'][k] for r in rows]) for k in ('rmse','max','k4')}
 item['compiled']={k:dist([r['vs_compiled'][k] for r in rows]) for k in ('rmse','max','k4')}
 ratios=[]
 for r in rows:
  floor=errors(baselines[r['state_id']]['eager'],baselines[r['state_id']]['compiled'])['rmse']
  ratios.append(r['vs_eager']['rmse']/floor)
 item['effect_over_eager_compiled_drift']=dist(ratios)
 item['states_above_drift']=sum(v>1 for v in ratios)
 worst=max(rows,key=lambda r:r['vs_eager']['max']); d=np.asarray(worst['action'])-baselines[worst['state_id']]['eager']; pos,channel=map(int,np.unravel_index(np.abs(d).argmax(),d.shape))
 item['largest_difference_location']=dict(key=worst['key'],action_position_zero_based=pos,channel_zero_based=channel,value=float(d[pos,channel]))
 effects.append(item)
pairs=[]
# Same-state contrasts, also aggregated at task level to avoid IID state/step claims.
for g in gate_rows:
 l,lo,hi=g['layer'],g['low'],g['high']
 for metric in ('rmse','k4'):
  diffs=[]; tasks=defaultdict(list)
  for i in ids:
   a=observations[(i,l,hi,'video',None)]['vs_eager'][metric]; b=observations[(i,l,lo,'video',None)]['vs_eager'][metric]
   diffs.append(a-b); tasks[tuple(cat['states'][i]['key'][:2])].append(a-b)
  pairs.append(dict(feature=g['feature'],contrast='high minus low, block all video',metric=metric,
   state_difference=dist(diffs),positive_states=sum(d>0 for d in diffs),positive_tasks=sum(np.mean(v)>0 for v in tasks.values()),
   per_task={str(k):float(np.mean(v)) for k,v in tasks.items()}))
for h in selected:
 l,head=h['layer'],h['head']
 for metric in ('rmse','k4'):
  tasks=defaultdict(list); diffs=[]
  for i in ids:
   diff=observations[(i,l,head,'camera',0)]['vs_eager'][metric]-observations[(i,l,head,'camera',1)]['vs_eager'][metric]
   diffs.append(diff); tasks[tuple(cat['states'][i]['key'][:2])].append(diff)
  pairs.append(dict(layer=l,head=head,contrast='block camera0 minus block camera1',metric=metric,state_difference=dist(diffs),
   positive_states=sum(d>0 for d in diffs),positive_tasks=sum(np.mean(v)>0 for v in tasks.values()),
   per_task={str(k):float(np.mean(v)) for k,v in tasks.items()}))
summary=dict(verified=True,aggregate_comparison=aggregate_comparison,states=len(x),tasks=12,episodes=36,per_state_shape=[10,L,H,32,len(names)],
 current_video_tokens=nv,action_tokens=32,head_dim=D,intervention_rows=len(found),
 zero_sham_rows=144,controls={k:dist(v) for k,v in control.items()},stability=verification,selection=gate_rows,effects=effects,contrasts=pairs,
 evidence_limits=['Compiled repeat outputs were not archived independently; zero repeat drift is a frozen-runner record.',
 'No raw Q/K archive; attention arithmetic and route verified by frozen source and CPU tests, distributions by tensor checks.',
 'Observational/ablation paths are eager; compiled-vs-eager drift is measured, not eliminated.'])
save(OUT/'INDEPENDENT_REVIEW.json',summary)
save(OUT/'REPRESENTATIVE_PROFILES.json',dict(names=names,rows=reps))
# Save independently computed data for plots and per-layer followup without reading all raw archives again.
np.savez_compressed(OUT/'REVIEW_ARRAYS.npz',state_step_mean=x,by_position=np.mean(by_pos,axis=0),spatial=np.mean(spatial,axis=0),names=names)
with (OUT/'intervention_task_metrics.csv').open('w') as f:
 writer=csv.writer(f);writer.writerow(['suite','task','layer','head','mode','camera','mean_rmse','mean_k4','worst_max'])
 for (task,key),rows in sorted(taskgroups.items(),key=str):
  writer.writerow([*task,*key,np.mean([r['vs_eager']['rmse'] for r in rows]),np.mean([r['vs_eager']['k4'] for r in rows]),max(r['vs_eager']['max'] for r in rows)])
print('INDEPENDENT_REVIEW_COMPLETE',json.dumps({'states':len(x),'interventions':len(found),'controls':summary['controls']}),flush=True)
