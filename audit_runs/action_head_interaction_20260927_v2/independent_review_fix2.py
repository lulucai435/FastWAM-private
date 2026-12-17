"""Independent NumPy FP64 replay of saved actual Q/K/V; no observer imports."""
from __future__ import annotations
import argparse,json,math,hashlib
from pathlib import Path
import numpy as np

F=("video_mass","action_mass","video_mean_visible","action_mean_visible","joint_entropy",
   "self","near","earlier","later","mean_index_distance","action_entropy",
   "video_entropy","video_peak","camera0_mass","camera1_mass","camera0_fraction",
   "camera1_fraction","camera0_x","camera0_y","camera0_dispersion",
   "camera1_x","camera1_y","camera1_dispersion","y_video_norm","y_action_norm",
   "y_combined_norm","y_video_norm_share","y_source_cosine","y_cancellation_ratio",
   "c_video_norm","c_action_norm","c_combined_norm","projected_video_norm_share",
   "source_cosine","cancellation_ratio")

def digest(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def ent(p,base):
 z=p[p>0]
 return float(-(z*np.log(z)).sum()/base)
def features(a,b):
 na=float(np.linalg.norm(a));nb=float(np.linalg.norm(b));total=na+nb
 return na,nb,float(np.linalg.norm(a+b)),na/total if total>1e-8 else math.nan,float(np.dot(a,b)/(na*nb)) if min(na,nb)>1e-8 else math.nan,float(np.linalg.norm(a+b)/total) if total>1e-8 else math.nan
def check(a,b,tol,name):
 if math.isnan(a) and math.isnan(b):return 0.
 e=abs(a-b)
 if not math.isfinite(e) or e>tol:raise AssertionError(f'{name}: {a} vs {b}; error {e}; bound {tol}')
 return e
def decode_bf16(bits):
 assert bits.dtype==np.uint16
 return (bits.astype(np.uint32)<<16).view(np.float32)

def replay_one(root,snapshot,cache):
 path=root/snapshot['file']
 assert digest(path)==snapshot['sha256']
 with np.load(path,allow_pickle=False) as a:
  q=a['q'].astype(np.float64);k=a['k'].astype(np.float64);v=a['v'].astype(np.float64)
  mask=a['mask'].astype(bool);w=a['o_weight'].astype(np.float64);bias=a['o_bias'].astype(np.float64)
  step,layer,head=(int(a[x]) for x in ('step','layer','head'))
  scale=float(a['scale']);sdpa=a['sdpa'].astype(np.float64)
  assert str(a['dtype'].item())=='torch.bfloat16'
  for name,array in (('q',q),('k',k),('v',v),('sdpa',sdpa),('o_weight',w),('o_bias',bias)):
   bits=a[f'{name}_bf16_bits']
   assert np.array_equal(decode_bf16(bits).astype(np.float64),array),f'{name} BF16 bit/value mismatch'
  assert np.array_equal(a['video_token_indices'],np.arange(98))
  assert np.array_equal(a['action_token_indices'],np.arange(98,130))
  assert np.array_equal(a['camera_token_ids'],np.tile(np.r_[np.zeros(7,int),np.ones(7,int)],7))
  assert str(a['head_layout'].item())=='b s (n d) -> b n s d; output weight [1024,24,128]'
 assert q.shape==(32,128) and k.shape==v.shape==(130,128) and mask.shape==(32,130)
 assert w.shape==(1024,128) and bias.shape==(1024,) and sdpa.shape==(32,128)
 assert scale==1/math.sqrt(128)
 key=(snapshot['state_id'],step) if 'state_id' in snapshot else None
 # The observer stores a *FP32* QK/softmax. Reconstruct that arithmetic
 # independently before comparing saved P; separately retain true FP64 P.
 scores64=(q@k.T)*scale
 scores32=(q.astype(np.float32)@k.astype(np.float32).T)*np.float32(scale)
 score_roundoff=float(np.max(np.abs(scores64[mask]-scores32[mask])))
 def softmax(scores):
  scores=np.where(mask,scores,-np.inf)
  scores=scores-np.max(scores,axis=1,keepdims=True)
  ex=np.exp(scores)
  return ex/ex.sum(axis=1,keepdims=True)
 p64=softmax(scores64)
 p32=softmax(scores32).astype(np.float64)
 for p0 in (p32,p64):
  assert np.isfinite(p0).all() and np.max(np.abs(p0.sum(1)-1))<1e-6 and np.max(p0[~mask],initial=0)==0
 p=p32
 pv,pa=p[:,:98],p[:,98:]
 yv=pv@v[:98];ya=pa@v[98:];y=yv+ya
 cv=yv@w.T;ca=ya@w.T
 assert np.max(np.abs((cv+ca)-(y@w.T)))<1e-10
 sid=int(snapshot['state_id'])
 if sid not in cache:
  with np.load(root/'per_state_descriptors'/f'state{sid:04d}.npz',allow_pickle=False) as a:
   cache[sid]=(a['p'],a['query'],a['valid'],a['visible'])
 saved_p,saved_q,saved_valid,visible=cache[sid]
 sp=saved_p[step,layer,head].astype(np.float64)
 max_p=float(np.max(np.abs(p-sp)))
 if max_p>1e-6:raise AssertionError(f'Independent FP32 P vs stored FP32 P: {max_p}')
 max_p64=float(np.max(np.abs(p64-sp)))
 # Softmax is Lipschitz in the score sup-norm. This input-specific rounding
 # bound checks the FP64 difference without pretending the two precisions match.
 if max_p64>2*score_roundoff+1e-6:
  raise AssertionError(f'FP64 P disagreement exceeds score-roundoff bound: {max_p64}, {score_roundoff}')
 max_field=0.;max_y=float(np.max(np.abs(y-sdpa)))
 yv64=p64[:,:98]@v[:98];ya64=p64[:,98:]@v[98:]
 cv64=yv64@w.T;ca64=ya64@w.T
 max_fp64_descriptor_difference=0.;fp64_validity_changes=0
 x=np.tile(((np.arange(14)%7)+.5)/7,7);ycoord=(np.repeat(np.arange(7),14)+.5)/7
 cams=np.tile(np.r_[np.zeros(7,int),np.ones(7,int)],7)
 idx=np.arange(32);dist=np.abs(idx[:,None]-idx[None,:])
 for row in range(32):
  vm=float(pv[row].sum());am=float(pa[row].sum())
  nv=int(visible[step,layer,head,row,0]);na=int(visible[step,layer,head,row,1])
  vals={'video_mass':vm,'action_mass':am,'video_mean_visible':vm/nv if nv else math.nan,
        'action_mean_visible':am/na if na else math.nan,
        'joint_entropy':ent(p[row],math.log(130))}
  if am>1e-6:
   a=pa[row]/am
   vals.update(self=float(a[row]),near=float(a[(dist[row]>=1)&(dist[row]<=2)].sum()),
    earlier=float(a[:row].sum()),later=float(a[row+1:].sum()),
    mean_index_distance=float(np.dot(a,dist[row])/31),
    action_entropy=ent(a,math.log(int(visible[step,layer,head,row,1]))) if visible[step,layer,head,row,1]>1 else 0.)
  if vm>1e-6:
   z=pv[row]/vm
   vals.update(video_entropy=ent(z,math.log(98)),video_peak=float(z.max()))
  for ci in (0,1):
   z=pv[row,cams==ci];mass=float(z.sum());vals[f'camera{ci}_mass']=mass
   if vm>1e-6:vals[f'camera{ci}_fraction']=mass/vm
   if mass>1e-6:
    z=z/mass;cx=float(np.dot(z,x[cams==ci]));cy=float(np.dot(z,ycoord[cams==ci]))
    vals[f'camera{ci}_x']=cx;vals[f'camera{ci}_y']=cy
    vals[f'camera{ci}_dispersion']=float(np.dot(z,(x[cams==ci]-cx)**2+(ycoord[cams==ci]-cy)**2))
  for prefix,aa,bb in (('y',yv[row],ya[row]),('c',cv[row],ca[row])):
   f=features(aa,bb)
   names=('y_video_norm','y_action_norm','y_combined_norm','y_video_norm_share','y_source_cosine','y_cancellation_ratio') if prefix=='y' else ('c_video_norm','c_action_norm','c_combined_norm','projected_video_norm_share','source_cosine','cancellation_ratio')
   vals.update(zip(names,f))
  for name,value in vals.items():
   tol=2e-4 if name in ('y_video_norm','y_action_norm','y_combined_norm','c_video_norm','c_action_norm','c_combined_norm') else 5e-5
   max_field=max(max_field,check(float(value),float(saved_q[step,layer,head,row,F.index(name)]),tol,name))
  for name in set(F)-set(vals):
   assert np.isnan(saved_q[step,layer,head,row,F.index(name)]),name
  # Recompute key allocation, connection, and output-combination descriptors
  # from the FP64 probability as a separate precision sensitivity record.
  vm64=float(p64[row,:98].sum());am64=float(p64[row,98:].sum())
  fp64vals={'video_mass':vm64,'action_mass':am64,
            'projected_video_norm_share':features(cv64[row],ca64[row])[3],
            'source_cosine':features(cv64[row],ca64[row])[4],
            'cancellation_ratio':features(cv64[row],ca64[row])[5]}
  if am64>1e-6:
   action_row=p64[row,98:]/am64
   fp64vals['self']=float(action_row[row])
   fp64vals['near']=float(action_row[(dist[row]>=1)&(dist[row]<=2)].sum())
  if vm64>1e-6:
   video_row=p64[row,:98]/vm64
   fp64vals['video_entropy']=ent(video_row,math.log(98))
  for name,value in fp64vals.items():
   stored=float(saved_q[step,layer,head,row,F.index(name)])
   if math.isfinite(value) and math.isfinite(stored):
    max_fp64_descriptor_difference=max(max_fp64_descriptor_difference,abs(value-stored))
   elif math.isfinite(value)!=math.isfinite(stored):fp64_validity_changes+=1
 max_fp64_reconstruction_difference=max(
  float(np.max(np.abs(p64-sp))),
  float(np.max(np.abs((yv64+ya64)-(yv+ya)))),
  float(np.max(np.abs((cv64+ca64)-(cv+ca)))))
 return dict(state_id=sid,step=step,layer=layer,head=head,max_probability_error=max_p,
  max_fp64_vs_saved_probability_error=max_p64,fp32_score_roundoff_bound=2*score_roundoff+1e-6,
  max_fp64_reconstruction_difference=max_fp64_reconstruction_difference,
  max_fp64_descriptor_difference=max_fp64_descriptor_difference,
  fp64_validity_changes=fp64_validity_changes,
  max_descriptor_error=max_field,max_explicit_vs_bf16_sdpa=max_y,verified_queries=32,
  source_decomposition_max=float(np.max(np.abs((yv+ya)-(p@v)))),
  projected_decomposition_max=float(np.max(np.abs((cv+ca)-(p@v)@w.T))))

def review_all(root):
 """Check full saved coverage and original plain-eager references independently."""
 here=Path(__file__).resolve().parent
 catalog=json.loads((here/'INPUTS.json').read_text());states=catalog['states']
 v1=here.parent.parent/'action_video_heads_20260926_v1' if here.name.startswith('frozen_v2') else here.parent/'action_video_heads_20260926_v1'
 v1_profile=json.loads((v1/'results_v1/PROFILE_COMPLETE.json').read_text())
 v1_archives={row['id']:row for row in v1_profile['states']}
 selection=json.loads((root/'selection.json').read_text())
 assert len(states)==108 and len(selection['new_metrics'])==3
 all_records=[];discovery={};max_row=0.;max_partition=0.;max_camera=0.
 for state in states:
  sid=state['id'];seeds=[None]
  if state['key'][2]==2:
   group=sorted((s for s in states if s['key'][:3]==state['key'][:3]),key=lambda s:s['key'][3])
   if sid==group[1]['id']:seeds+=[101,202,303]
  for seed in seeds:
   stem=f'{sid:04d}'+('' if seed is None else f'_seed{seed}')
   record=json.loads((root/'records'/f'{stem}.json').read_text())
   path=root/record['file'];assert digest(path)==record['sha256']
   assert record['observer_equal_eager'] and record['rng_unchanged'] and record['steps']==10
   if seed is None:
    old_path=v1/'results_v1/states'/f'{sid:04d}.npz'
    assert digest(old_path)==v1_archives[sid]['sha256']
    with np.load(old_path,allow_pickle=False) as old:expected_action=old['eager']
   else:
    ref=json.loads((root/'noise_probe'/f'state{sid:04d}_seed{seed}_reference.json').read_text())
    expected_action=np.asarray(ref['action'],dtype=np.float32)
    assert np.array_equal(np.asarray(ref['schedule'],dtype=np.float32),
     np.asarray(state['expected']['timesteps'],dtype=np.float32))
    noise_path=root/'noise_probe'/f'state{sid:04d}_seed{seed}_noise.npy'
    with noise_path.open('rb') as nf:noise=np.load(nf,allow_pickle=False)
    assert noise.shape==(32,7) and noise.dtype==np.float32
    assert hashlib.sha256(noise.tobytes()).hexdigest()==record['noise_sha256']
   with np.load(path,allow_pickle=False) as z:
    assert z['p'].shape==(10,30,24,32,130)
    assert z['query'].shape==(10,30,24,32,len(F))
    assert z['matrix'].shape==(10,30,24,5)
    assert z['valid'].shape==(10,30,24,32,8)
    assert z['visible'].shape==(10,30,24,32,2)
    assert z['action'].shape==(32,7) and np.array_equal(z['action'],expected_action)
    assert np.array_equal(z['timesteps'],np.asarray(state['expected']['timesteps'],dtype=np.float32))
    p=z['p'];q=z['query'].astype(np.float64);v=q[...,F.index('video_mass')];a=q[...,F.index('action_mass')]
    assert np.isfinite(p).all() and np.isfinite(v).all() and np.isfinite(a).all()
    max_row=max(max_row,float(np.max(np.abs(p.sum(-1)-1))))
    max_partition=max(max_partition,float(np.max(np.abs(v+a-1))))
    max_camera=max(max_camera,float(np.max(np.abs(q[...,F.index('camera0_mass')]+q[...,F.index('camera1_mass')]-v))))
    if seed is None and state['phase']=='discovery':
     discovery[sid]=dict(action=a,video=v,projected=q[...,F.index('projected_video_norm_share')],
      selfnear=q[...,F.index('self')]+q[...,F.index('near')],incoming=z['matrix'][...,0])
   all_records.append(dict(state_id=sid,seed=seed,archive_sha256=record['sha256']))
 assert len(all_records)==144 and len(discovery)==36
 assert max(max_row,max_partition,max_camera)<=2e-6
 verify_selection(states,discovery,selection)
 return dict(records=144,main=108,probes=36,discovery=36,archive_hashes_and_actions='pass',
  max_probability_row_error=max_row,max_source_partition_error=max_partition,
  max_camera_partition_error=max_camera,selection_rule='pass')

def verify_selection(states,discovery,selection):
 """Recompute the fixed discovery-only maximum eligible within-layer gaps."""
 ds=[s for s in states if s['phase']=='discovery'];assert len(ds)==36
 for metric,item in enumerate(selection['new_metrics']):
  mean=np.full((30,24),np.nan);eligible=np.zeros((30,24),bool)
  for layer in range(30):
   for head in range(24):
    record_means=[];coverage=[]
    for state in ds:
     r=discovery[state['id']];mass=r['action'][:,layer,head]
     if metric==0:
      ok=(mass>=.05)&np.isfinite(r['selfnear'][:,layer,head]);data=r['selfnear'][:,layer,head]
     elif metric==1:
      ok=mass>=.05;data=r['incoming'][:,layer,head]
     else:
      projected=r['projected'][:,layer,head]
      ok=np.isfinite(projected);data=projected-r['video'][:,layer,head]
     coverage.append(float(ok.mean()))
     if metric==1:
      good=data[np.isfinite(data)]
     else:good=data[ok&np.isfinite(data)]
     record_means.append(float(good.mean()) if len(good) else math.nan)
    if float(np.mean(coverage))>=.8 and np.isfinite(record_means).all():
     eligible[layer,head]=True;mean[layer,head]=float(np.mean(record_means))
  candidates=[]
  for layer in range(30):
   hs=np.flatnonzero(eligible[layer])
   for lo in hs:
    for hi in hs:
     if lo!=hi and mean[layer,hi]>=mean[layer,lo]:candidates.append((float(mean[layer,hi]-mean[layer,lo]),layer,int(lo),int(hi)))
  candidates.sort(key=lambda z:(-z[0],z[1],z[2],z[3]))
  expected=candidates[0] if candidates else None;actual=item['winner']
  if expected is None:assert actual is None
  else:
   assert (actual['layer'],actual['low'],actual['high'])==expected[1:]
   assert abs(actual['gap']-expected[0])<5e-6
  assert item['qualifying_heads']==int(eligible.sum())

def main():
 ap=argparse.ArgumentParser();ap.add_argument('result',type=Path);args=ap.parse_args();root=args.result
 coverage=review_all(root)
 pre=json.loads((root/'PREFLIGHT_COMPLETE.json').read_text());records=[];cache={}
 for sid in pre['states']:
  rec=json.loads((root/'records'/f'{sid:04d}.json').read_text())
  for sample in rec['snapshots']:
   records.append(replay_one(root,dict(sample,state_id=sid),cache))
 assert len(records)==144 and len({(r['state_id'],r['step'],r['layer'],r['head']) for r in records})==144
 out=dict(status='pass',method='independent NumPy FP32 replay of stored diagnostic arithmetic; separate FP64 Q/K/V softmax and Y/C precision comparison',
  snapshots=len(records),queries=32*len(records),max_probability_error=max(r['max_probability_error'] for r in records),
  max_descriptor_error=max(r['max_descriptor_error'] for r in records),
  max_fp64_vs_saved_probability_error=max(r['max_fp64_vs_saved_probability_error'] for r in records),
  max_fp64_reconstruction_difference=max(r['max_fp64_reconstruction_difference'] for r in records),
  max_fp64_descriptor_difference=max(r['max_fp64_descriptor_difference'] for r in records),
  fp64_validity_changes=sum(r['fp64_validity_changes'] for r in records),
  max_source_decomposition_error=max(r['source_decomposition_max'] for r in records),
  max_projected_decomposition_error=max(r['projected_decomposition_max'] for r in records),
  max_explicit_vs_bf16_sdpa=max(r['max_explicit_vs_bf16_sdpa'] for r in records),
  full_coverage=coverage,records=records)
 (root/'INDEPENDENT_REVIEW.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print('INDEPENDENT_REVIEW_PASS',len(records),out['max_probability_error'],out['max_descriptor_error'])
if __name__=='__main__':main()
