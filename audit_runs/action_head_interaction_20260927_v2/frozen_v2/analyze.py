"""Summarize the frozen v2 audit without treating queries/heads as IID replicates."""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

F=("video_mass","action_mass","video_mean_visible","action_mean_visible","joint_entropy",
 "self","near","earlier","later","mean_index_distance","action_entropy","video_entropy",
 "video_peak","camera0_mass","camera1_mass","camera0_fraction","camera1_fraction",
 "camera0_x","camera0_y","camera0_dispersion","camera1_x","camera1_y","camera1_dispersion",
 "y_video_norm","y_action_norm","y_combined_norm","y_video_norm_share","y_source_cosine",
 "y_cancellation_ratio","c_video_norm","c_action_norm","c_combined_norm",
 "projected_video_norm_share","source_cosine","cancellation_ratio")
METRICS=('video_mass','self_plus_near','incoming_top1_mass','video_query_js',
 'projected_video_norm_share','source_cosine','cancellation_ratio',
 'camera0_fraction','video_entropy','video_peak','earlier','later','mean_index_distance',
 'action_entropy','y_source_cosine','y_cancellation_ratio',
 'c_video_norm','c_action_norm','c_combined_norm','camera0_dispersion','camera1_dispersion')

def write(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda a:a.item() if isinstance(a,np.generic) else a.tolist())+'\n')
def finite(x):
 a=np.asarray(x,dtype=np.float64);a=a[np.isfinite(a)]
 return dict(n=int(len(a)),mean=float(a.mean()) if len(a) else None,sd=float(a.std()) if len(a) else None,
  min=float(a.min()) if len(a) else None,max=float(a.max()) if len(a) else None)
def safe_mean(x,axis=None):
 with np.errstate(invalid='ignore'):
  n=np.isfinite(x).sum(axis=axis);s=np.nansum(x,axis=axis)
 return np.divide(s,n,out=np.full_like(s,np.nan,dtype=np.float64),where=n>0)
def pack(x):return np.where(np.isfinite(x),x,None).tolist()

def load_record(root,rec,threshold=1e-6):
 with np.load(root/rec['file'],allow_pickle=False) as z:
  q=z['query'].astype(np.float64);m=z['matrix'].astype(np.float64)
  action=q[...,F.index('action_mass')];video=q[...,F.index('video_mass')]
  extra=('camera0_fraction','video_entropy','video_peak','earlier','later',
   'mean_index_distance','action_entropy','y_source_cosine','y_cancellation_ratio',
   'c_video_norm','c_action_norm','c_combined_norm','camera0_dispersion','camera1_dispersion')
  values=np.stack((video,q[...,F.index('self')]+q[...,F.index('near')],
   np.broadcast_to(m[...,0,None],video.shape),np.broadcast_to(m[...,3,None],video.shape),
   q[...,F.index('projected_video_norm_share')],q[...,F.index('source_cosine')],
   q[...,F.index('cancellation_ratio')],*(q[...,F.index(name)] for name in extra)),axis=-1)
  values[...,1]=np.where(action>threshold,values[...,1],np.nan)
  values[...,3]=np.where(video>threshold,values[...,3],np.nan)
  for name in ('camera0_fraction','video_entropy','video_peak','camera0_dispersion','camera1_dispersion'):
   j=METRICS.index(name);values[...,j]=np.where(video>threshold,values[...,j],np.nan)
  for name in ('earlier','later','mean_index_distance','action_entropy'):
   j=METRICS.index(name);values[...,j]=np.where(action>threshold,values[...,j],np.nan)
  # Matrix statistic is held for step averaging only. It is never used as 32 IID rows.
  return safe_mean(values,axis=3),q,m

def decompose(a):
 """Balanced nested variance of task -> episode -> state -> step, per head."""
 # a: task(12), episode(3), state(3), step(10), layer, head.
 assert a.shape[:4]==(12,3,3,10)
 grand=safe_mean(a,axis=(0,1,2,3));task=safe_mean(a,axis=(1,2,3))
 episode=safe_mean(a,axis=(2,3));state=safe_mean(a,axis=3)
 terms=[safe_mean((task-grand[None])**2,axis=0),
  safe_mean((episode-task[:,None])**2,axis=(0,1)),
  safe_mean((state-episode[:,:,None])**2,axis=(0,1,2)),
  safe_mean((a-state[:,:,:,None])**2,axis=(0,1,2,3))]
 between=safe_mean((grand-safe_mean(grand,axis=1)[:,None])**2,axis=1)
 return dict(components=np.stack(terms),between_head_within_layer=between)

def select_values(root,rows,states,selection):
 reports=[]
 for item in selection['new_metrics']:
  win=item['winner']
  if win is None:
   reports.append(dict(metric=item['metric'],winner=None,reason='no eligible discovery pair'));continue
  name=item['metric'];l=win['layer'];lo=win['low'];hi=win['high']
  diffs=[]
  for state in states:
   sid=state['id'];r=rows[sid]
   if name=='self_plus_near':idx=1
   elif name=='incoming_top1_mass':idx=2
   else:idx=4
   gap=r[:,l,hi,idx]-r[:,l,lo,idx] if name!='projected_share_minus_raw_mass' else (r[:,l,hi,4]-r[:,l,hi,0])-(r[:,l,lo,4]-r[:,l,lo,0])
   val=float(safe_mean(gap))
   diffs.append(dict(state_id=sid,key=state['key'],phase=state['phase'],gap=val if math.isfinite(val) else None))
  for phase in ('discovery','validation'):
   v=[r for r in diffs if r['phase']==phase and r['gap'] is not None]
   taskkeys=sorted(set(tuple(r['key'][:2]) for r in v))
   task=[dict(task=list(k),mean_gap=float(np.mean([r['gap'] for r in v if tuple(r['key'][:2])==k]))) for k in taskkeys]
   for r in task:r['direction_retained']=r['mean_gap']>0
   reports.append(dict(metric=name,phase=phase,layer=l,low=lo,high=hi,
    state_count=len(v),positive_states=sum(r['gap']>0 for r in v),
    task_count=len(task),positive_tasks=sum(t['direction_retained'] for t in task),
    gap=finite([r['gap'] for r in v]),counterexamples=[r for r in v if r['gap']<=0],tasks=task))
 return reports

def matrix_comparison(a,b):
 """Compare query-preserving source-conditional matrices, not just their entropy."""
 out={}
 for name,sl in (('video',slice(0,98)),('action',slice(98,130))):
  x=a[...,sl].astype(np.float64);y=b[...,sl].astype(np.float64)
  mx=x.sum(-1);my=y.sum(-1);valid=(mx>1e-6)&(my>1e-6)
  px=np.divide(x,mx[...,None],out=np.zeros_like(x),where=mx[...,None]>0)
  py=np.divide(y,my[...,None],out=np.zeros_like(y),where=my[...,None]>0)
  mean=(px+py)/2
  def kl(p,m):
   with np.errstate(divide='ignore',invalid='ignore'):
    return np.sum(np.where(p>0,p*np.log2(np.divide(p,m,out=np.ones_like(p),where=m>0)),0),axis=-1)
  js=.5*(kl(px,mean)+kl(py,mean));js=np.where(valid,js,np.nan)
  out[name]=dict(coverage=float(valid.mean()),mean_js=finite(js),
    early=finite(js[:,0:4]),middle=finite(js[:,14:18]),late=finite(js[:,28:32]),
    max_query_js=float(np.nanmax(js)) if np.isfinite(js).any() else None)
 return out

def plot(root,states,rows,selection,noise,representative):
 figs=root/'figures';figs.mkdir(exist_ok=True)
 chosen=[tuple(x) for x in representative]
 for l,h in chosen:
  a=np.stack([rows[s['id']][:,l,h] for s in states])
  sid=states[0]['id']
  with np.load(root/'per_state_descriptors'/f'state{sid:04d}.npz',allow_pickle=False) as z:
   q=z['query'][:,l,h].astype(np.float64)
  fig,ax=plt.subplots(2,3,figsize=(14,7))
  mass=safe_mean(a[...,0],axis=0);ax[0,0].plot(mass,label='video');ax[0,0].plot(1-mass,label='action')
  ax[0,0].set(title='Raw source mass',xlabel='Denoising step',ylim=(0,1));ax[0,0].legend()
  for axis,j,label,ylim in ((ax[0,1],4,'Projected video norm share',(0,1)),
                            (ax[0,2],5,'Projected source cosine',(-1,1))):
   axis.plot(safe_mean(a[...,j],axis=0));axis.set(title=label,xlabel='Denoising step',ylim=ylim);axis.grid(alpha=.2)
  for axis,j,label,limits in ((ax[1,0],F.index('video_mass'),'Video mass',(0,1)),
                              (ax[1,1],F.index('projected_video_norm_share'),'Projected share',(0,1)),
                              (ax[1,2],F.index('cancellation_ratio'),'Cancellation ratio',(0,1))):
   im=axis.imshow(q[...,j],aspect='auto',vmin=limits[0],vmax=limits[1],cmap='viridis')
   axis.set(title=f'State {sid}: {label}',xlabel='Action query position',ylabel='Denoising step')
   fig.colorbar(im,ax=axis,fraction=.046)
  fig.suptitle(f'L{l} H{h}: source allocation and output combination');fig.tight_layout()
  fig.savefig(figs/f'L{l:02d}_H{h:02d}_source.png',dpi=140);plt.close(fig)
 # Representative full connection matrices are individual states, never a cohort-only average.
 for l,h in chosen:
  candidates=[s for s in states if s['phase']=='discovery']
  sid=candidates[0]['id'];path=root/'per_state_descriptors'/f'state{sid:04d}.npz'
  with np.load(path,allow_pickle=False) as z:p=z['p'][0,l,h];q=z['query'][0,l,h]
  rgb=np.load(root/'rgb'/f'state{sid:04d}.npy',allow_pickle=False)
  assert rgb.shape==(224,448,3) and rgb.dtype==np.uint8
  fig,ax=plt.subplots(2,3,figsize=(14,8))
  ax[0,0].imshow(p[:,98:],aspect='auto',vmin=0);ax[0,0].set(title='Action→action',xlabel='Action key',ylabel='Action query')
  ax[0,1].imshow(p[:,:98],aspect='auto',vmin=0);ax[0,1].set(title='Action→video, 98 tokens',xlabel='Video key',ylabel='Action query')
  ax[0,2].imshow(p[15,:98].reshape(7,14),aspect='auto',vmin=0);ax[0,2].axvline(6.5,color='white',linewidth=.7)
  ax[0,2].set(title='Query 15, camera-local 7×7 + 7×7',xlabel='Video token x',ylabel='Video token y')
  for axis,lo,hi,label in zip(ax[1],(0,14,28),(4,18,32),('early 0–3','middle 14–17','late 28–31')):
   vrows=p[lo:hi,:98].astype(np.float64);mass=vrows.sum(-1)
   vrows=vrows[mass>1e-6]
   heat=vrows/mass[mass>1e-6][:,None] if len(vrows) else np.full((1,98),np.nan)
   heat=safe_mean(heat,axis=0).reshape(7,14)
   up=np.kron(heat,np.ones((32,32)))
   axis.imshow(rgb);axis.imshow(up,alpha=.55,cmap='inferno',vmin=0,vmax=np.nanmax(up) if np.isfinite(up).any() else 1)
   axis.axvline(223.5,color='cyan',linewidth=1);axis.set(title=f'RGB + conditional map: {label}',xticks=[],yticks=[])
  fig.suptitle(f'State {sid}, step 0, L{l} H{h}');fig.tight_layout();fig.savefig(figs/f'L{l:02d}_H{h:02d}_connections.png',dpi=140);plt.close(fig)
 # Cohort variation, held-out pair gaps, query positions and fixed-observation noise.
 fig,ax=plt.subplots(2,2,figsize=(13,8))
 for l,h in chosen[:8]:
  vals=np.asarray([safe_mean(rows[s['id']][:,l,h,0]) for s in states])
  ax[0,0].plot(vals,label=f'L{l}H{h}',alpha=.7)
 ax[0,0].axvline(35.5,color='black',linewidth=.7,linestyle='--')
 ax[0,0].set(title='State variation: video mass',xlabel='Frozen state order',ylabel='Mean mass')
 ax[0,0].legend(fontsize=6,ncol=2)
 pair=next((x for x in selection['new_metrics'] if x['winner']),None)
 if pair:
  win=pair['winner'];l=win['layer'];lo=win['low'];hi=win['high']
  j={'self_plus_near':1,'incoming_top1_mass':2,'projected_share_minus_raw_mass':4}[pair['metric']]
  for state in states:
   r=rows[state['id']]
   gap=(r[:,l,hi,j]-r[:,l,lo,j]) if j!=4 else \
       ((r[:,l,hi,4]-r[:,l,hi,0])-(r[:,l,lo,4]-r[:,l,lo,0]))
   value=float(safe_mean(gap))
   if math.isfinite(value):
    x=0 if state['phase']=='discovery' else 1
    ax[0,1].scatter(x+(state['id']%9-4)*.012,value,s=10,
      color='crimson' if value<=0 else 'steelblue',alpha=.65)
  ax[0,1].axhline(0,color='black',linewidth=.7)
  ax[0,1].set(xticks=[0,1],xticklabels=['Discovery ep0','Validation ep1/2'],
   ylabel='High − low state gap',title=f"Fixed pair L{l} H{lo}→H{hi}: {pair['metric']}")
 for item in noise['heads'][:8]:
  ax[1,0].scatter(item['original_video_mass'],item['max_abs_noise_delta_video_mass'],s=15)
 ax[1,0].set(title='Fixed observation, 3 noise seeds',xlabel='Original video mass',ylabel='Max absolute step delta')
 l,h=chosen[0]
 with np.load(root/'per_state_descriptors'/f"state{states[0]['id']:04d}.npz",allow_pickle=False) as z:
  position=safe_mean(z['query'][:,l,h,:,F.index('video_mass')],axis=0)
 ax[1,1].plot(np.arange(32),position)
 ax[1,1].set(title=f'State {states[0]["id"]}, L{l}H{h}: position dependence',
  xlabel='Action query position',ylabel='Video mass')
 fig.tight_layout();fig.savefig(figs/'stability_and_noise.png',dpi=140);plt.close(fig)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('result',type=Path);args=ap.parse_args();root=args.result
 raw=json.loads((root/'RAW_COMPLETE.json').read_text());assert raw['diagnostic_calls']==144
 inputs=json.loads((Path(__file__).resolve().parent/'INPUTS.json').read_text());states=inputs['states']
 selection=json.loads((root/'selection.json').read_text());runtime=json.loads((root/'runtime.json').read_text())
 assert len(states)==108 and runtime['diagnostic_calls']==144
 records={s['id']:json.loads((root/'records'/f"{s['id']:04d}.json").read_text()) for s in states}
 selected=[tuple(x) for x in selection['all_selected']]
 rows={};query_profiles={};position_profiles={}
 selected_position={f'L{l}H{h}':dict(sum=np.zeros((32,len(F))),count=np.zeros((32,len(F)))) for l,h in selected}
 for state in states:
  sid=state['id'];step,q,m=load_record(root,records[sid]);rows[sid]=step
  if sid==states[0]['id']:
   query_profiles['video_mass']=np.zeros((30,24,32));position_profiles['n']=0
  query_profiles['video_mass']+=safe_mean(q[...,F.index('video_mass')],axis=0)
  position_profiles['n']+=1
  for l,h in selected:
   pos=safe_mean(q[:,l,h],axis=0);item=selected_position[f'L{l}H{h}']
   item['sum']+=np.where(np.isfinite(pos),pos,0);item['count']+=np.isfinite(pos)
 query_profiles['video_mass']/=position_profiles['n']
 taskkeys=sorted(set(tuple(s['key'][:2]) for s in states))
 a=np.full((12,3,3,10,30,24,len(METRICS)),np.nan)
 for state in states:
  k=state['key'];a[taskkeys.index(tuple(k[:2])),k[2],sorted(s['key'][3] for s in states if s['key'][:3]==k[:3]).index(k[3])]=rows[state['id']]
 assert np.isfinite(a[...,0]).all()
 per_task=safe_mean(a,axis=(1,2,3));per_head=safe_mean(per_task,axis=0);per_layer=safe_mean(per_head,axis=1)
 component={};head_variances=[];layer_between=[]
 for j,name in enumerate(METRICS):
  z=decompose(a[...,j]);head_variances.append(z['components']);layer_between.append(z['between_head_within_layer'])
  within=float(safe_mean(z['components']));between=float(safe_mean(z['between_head_within_layer']))
  component[name]=dict(
   mean_within_head=[finite(x) for x in z['components']],
   within_head_variance_by_layer=pack(safe_mean(z['components'],axis=2).T),
   between_head_variance_by_layer=pack(z['between_head_within_layer']),
   aggregate_within_variance=within,aggregate_between_variance=between,
   aggregate_between_fraction=between/(between+within) if between>1e-12 else None,
   stability_ratio_by_layer=pack(np.divide(z['between_head_within_layer'],
     z['between_head_within_layer']+np.nansum(z['components'],axis=(0,2)),
     out=np.full(30,np.nan),where=z['between_head_within_layer']>1e-12)))
 head_rows=[]
 for l,h in selected:
  item=dict(layer=l,head=h)
  for j,name in enumerate(METRICS):
   item[name]=dict(discovery=finite([safe_mean(rows[s['id']][:,l,h,j]) for s in states if s['phase']=='discovery']),
    validation=finite([safe_mean(rows[s['id']][:,l,h,j]) for s in states if s['phase']=='validation']),
    per_task=pack(per_task[:,l,h,j]))
  position=selected_position[f'L{l}H{h}']
  position_mean=np.divide(position['sum'],position['count'],out=np.full_like(position['sum'],np.nan),where=position['count']>0)
  item['query_position_profiles']={name:pack(position_mean[:,F.index(name)]) for name in
   ('video_mass','self','near','video_entropy','projected_video_norm_share','source_cosine','cancellation_ratio')}
  head_rows.append(item)
 write(root/'stability_summary.json',dict(metrics=METRICS,variance_partition=component,
  selected_heads=head_rows,selection_validation=select_values(root,rows,states,selection),
  task_keys=[list(x) for x in taskkeys],query_position_video_mass_by_head=pack(query_profiles['video_mass'])))
 np.savez_compressed(root/'stability_summary.npz',per_task_mean=per_task,per_head_mean=per_head,
  per_layer_mean=per_layer,within_head_variance=np.stack(head_variances),
  between_head_variance_within_layer=np.stack(layer_between),metric_names=np.asarray(METRICS),
  task_keys=np.asarray(taskkeys,dtype=str))
 noise_heads=[];noise_rows=[];probe_records=[];probe_overheads=[]
 for task in taskkeys:
  ss=sorted([s for s in states if tuple(s['key'][:2])==task and s['key'][2]==2],key=lambda s:s['key'][3]);s=ss[1]
  base=rows[s['id']];seeds=[];indices=[]
  with np.load(root/records[s['id']]['file'],allow_pickle=False) as z:base_index=z['incoming_index'].copy()
  for seed in (101,202,303):
   rec=json.loads((root/'records'/f"{s['id']:04d}_seed{seed}.json").read_text())
   probe_records.append(rec)
   ref=json.loads((root/'noise_probe'/f"state{s['id']:04d}_seed{seed}_reference.json").read_text())
   probe_overheads.append(rec['duration_seconds']-ref['duration_seconds'])
   step,_,_=load_record(root,rec);seeds.append(step)
   with np.load(root/rec['file'],allow_pickle=False) as z:indices.append(z['incoming_index'].copy())
  stack=np.stack(seeds);noise_rows.append(dict(task=list(task),state_id=s['id'],seeds=[101,202,303]))
  for l,h in selected:
   metric_summary={}
   for j,name in enumerate(METRICS):
    orig=float(safe_mean(base[:,l,h,j]));seed_means=safe_mean(stack[:,:,l,h,j],axis=1)
    delta=stack[:,:,l,h,j]-base[None,:,l,h,j]
    finite_delta=delta[np.isfinite(delta)]
    metric_summary[name]=dict(original=orig if math.isfinite(orig) else None,
      seed_means=pack(seed_means),max_abs_step_delta=float(np.max(np.abs(finite_delta))) if len(finite_delta) else None)
   top1_changes=[int(np.sum(ix[:,l,h]!=base_index[:,l,h])) for ix in indices]
   noise_heads.append(dict(task=list(task),state_id=s['id'],layer=l,head=h,
    original_video_mass=metric_summary['video_mass']['original'],
    max_abs_noise_delta_video_mass=metric_summary['video_mass']['max_abs_step_delta'],
    top1_action_column_changes_per_seed=top1_changes,metrics=metric_summary))
 write(root/'noise_probe.json',dict(tasks=noise_rows,heads=noise_heads,
  interpretation='Fixed observation, independently generated noise; descriptive stochastic sensitivity only'))
 thresholds=(1e-8,1e-6,1e-4)
 sensitivity={t:dict(coverage=[],video_mass=[],projected_share=[],action_coverage=[],
   selected_action_self_plus_near={f'L{l}H{h}':[] for l,h in selected}) for t in thresholds}
 near=(np.abs(np.arange(32)[:,None]-np.arange(32)[None,:])<=2).astype(np.float64)
 for state in states:
  with np.load(root/records[state['id']]['file'],allow_pickle=False) as z:
   q=z['query'];vm=q[...,F.index('video_mass')];am=q[...,F.index('action_mass')]
   pm=q[...,F.index('projected_video_norm_share')]
   # Use the original joint P to recover conditional action rows at each cutoff.
   p=z['p']
   for threshold in thresholds:
    agg=sensitivity[threshold];ok=(vm>threshold)&np.isfinite(pm)
    agg['coverage'].append(float(ok.mean()));agg['video_mass'].append(float(safe_mean(np.where(ok,vm,np.nan))))
    agg['projected_share'].append(float(safe_mean(np.where(ok,pm,np.nan))))
    agg['action_coverage'].append(float((am>threshold).mean()))
    for l,h in selected:
     mass=am[:,l,h].astype(np.float64);part=p[:,l,h,:,98:].astype(np.float64)
     good=mass>threshold
     score=np.einsum('tij,ij->ti',part,near)/np.where(good,mass,1)
     agg['selected_action_self_plus_near'][f'L{l}H{h}'].append(float(safe_mean(np.where(good,score,np.nan))))
 sensitivities=[]
 for threshold in thresholds:
  x=sensitivity[threshold]
  sensitivities.append(dict(threshold=threshold,coverage=finite(x['coverage']),
   video_mass=finite(x['video_mass']),projected_share=finite(x['projected_share']),
   action_coverage=finite(x['action_coverage']),
   selected_action_self_plus_near={k:finite(v) for k,v in x['selected_action_self_plus_near'].items()}))
 gates={k:max(r['numerical_gates'][k] for r in records.values()) for k in next(iter(records.values()))['numerical_gates']}
 write(root/'numerical_controls.json',dict(gates=gates,all_main_actions_equal_eager=all(r['observer_equal_eager'] for r in records.values()),
  all_main_rng_unchanged=all(r['rng_unchanged'] for r in records.values()),
  all_probe_actions_equal_eager=all(r['observer_equal_eager'] for r in probe_records),
  all_probe_rng_unchanged=all(r['rng_unchanged'] for r in probe_records),
  thresholds=sensitivities,diagnostic_calls=runtime['diagnostic_calls'],reference_calls=runtime['plain_probe_reference_calls'],
  paired_probe_observer_wall_overhead_seconds=finite(probe_overheads),
  diagnostic_seconds_total=runtime['diagnostic_seconds_total'],
  plain_reference_seconds_total=runtime['plain_reference_seconds_total'],
  peak_gpu_allocated_bytes=runtime['peak_allocated_bytes']))
 rep=root/'representative_matrices';rep.mkdir(exist_ok=True)
 comparisons=[]
 lead=states[0];lead_task=lead['key'][:2]
 representative_states=[lead]+[next(s for s in states if s['key'][:2]==lead_task and s['key'][2]==episode)
  for episode in (1,2)]
 for l,h in selected:
  per_head=[]
  for state in representative_states:
   sid=state['id']
   with np.load(root/records[sid]['file'],allow_pickle=False) as z:
    p=z['p'][:,l,h];q=z['query'][:,l,h];m=z['matrix'][:,l,h];ix=z['incoming_index'][:,l,h]
   per_head.append((sid,p,ix))
   np.savez_compressed(rep/f'L{l:02d}_H{h:02d}_state{sid:04d}.npz',joint_p=p,action_to_action=p[...,98:],
    action_to_video=p[...,:98],query=q,matrix=m,incoming_top1_index=ix,
    camera_grid=np.tile(np.r_[np.zeros(7,int),np.ones(7,int)],7),state_id=sid,layer=l,head=h)
  sid0,p0,i0=per_head[0]
  for sid,p,ix in per_head[1:]:
   comparisons.append(dict(layer=l,head=h,discovery_state=sid0,validation_state=sid,
     top1_action_column_changed_steps=int(np.sum(i0!=ix)),
     top1_action_column_discovery=i0.tolist(),top1_action_column_validation=ix.tolist(),
     **matrix_comparison(p0,p)))
 write(root/'matrix_comparison.json',dict(records=comparisons,
  interpretation='Paired frozen states in one task across episode0/1/2; full matrices remain archived'))
 plot(root,states,rows,selection,dict(heads=noise_heads),selected)
 assert len(list(rep.glob('*.npz')))==3*len(selected)
 write(root/'ANALYSIS_COMPLETE.json',dict(status='complete',representative_heads=len(selected),
  representative_files=3*len(selected),figures=len(list((root/'figures').glob('*.png')))))
 print('ANALYSIS_COMPLETE',len(selected),len(noise_heads),len(list((root/'figures').glob('*.png'))))
if __name__=='__main__':main()
