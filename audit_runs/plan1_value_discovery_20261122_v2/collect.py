import importlib.util,time,traceback
from pathlib import Path
import numpy as np
from io_utils import ROOT,AUD,BASE,read,write,sha,verify

def main():
 verify()
 spec=importlib.util.spec_from_file_location('frontier_rt',AUD/'corrected_budget_frontier_20261108_v1/run_experiment.py');rt=importlib.util.module_from_spec(spec);spec.loader.exec_module(rt);rt.import_runtime()
 torch=rt.torch;torch.set_num_threads(8);assert torch.cuda.is_available()
 from action_probe import ActionReadCapture,run_first_action_step,attention_readout
 from video_policy import PromptCache
 from world_io import input_arrays
 (ROOT/'features/runtime').mkdir(parents=True,exist_ok=True)
 model,meta=rt.load_model(ROOT/'features/runtime');model.encode_prompt=PromptCache(model.encode_prompt);write(ROOT/'features/RUNTIME.json',meta)
 def cpu(x):return x.detach().float().cpu().numpy().copy()
 class Capture:
  def __call__(self,*args):self.args=args;return args[0]
 capture=Capture();infer=rt.adapt_infer(model,capture)
 class FullObserver:
  def reset(self):self.values=[[] for _ in range(30)];self.count=0
  def __call__(self,t,l,before,after,residual,skip):
   assert not skip and (t,l)==divmod(self.count,30);self.count+=1
   self.values[l].append(cpu(residual).reshape(-1))
  def finish(self):
   assert self.count==300
   sims=[];norms=[]
   for values in self.values:
    x=np.stack(values);norm=np.linalg.norm(x,axis=1);s=x@x.T/np.maximum(norm[:,None]*norm[None,:],1e-16)
    sims.append(np.clip(s,-1,1));norms.append(norm)
   first=np.stack([x[0] for x in self.values[:3]]);self.values=[]
   return np.stack(sims),np.stack(norms),first
 obs=FullObserver();full=rt.ActionLoop(model,observer=obs)
 class LowObserver:
  def reset(self):self.second=[];self.first_hidden=None
  def __call__(self,t,l,before,after,residual,skip):
   if t==1 and l<3:
    assert not skip;self.second.append(cpu(residual).reshape(-1))
   if t==0 and l==29:self.first_hidden=cpu(after[:, :8].mean(1)).reshape(-1)
 lowobs=LowObserver();bank={a['calls']:np.asarray(a['mask'],bool) for a in read(ROOT/'SCHEDULES.json')['arms']}
 assert all(not m[0].any() and not m[1,:3].any() for m in bank.values())
 low=rt.ActionLoop(model,mask=bank[97].tolist(),observer=lowobs)
 high=rt.ActionLoop(model,mask=bank[165].tolist())
 layers=[2,14,29];tri=np.triu(np.ones((10,10),bool),1)
 def pack_attention(features,values):
  # Per-depth/head: mass, entropy, three camera masses, concentration, x/y center.
  sel=features['world_conditional_weights_by_head'][layers]
  joint=features['world_weights_by_head'][layers]
  grid=sel.reshape(len(layers),sel.shape[1],12,10)
  cam=torch.stack([grid[:,:,:8,:].sum((-1,-2)),grid[:,:,8:,:5].sum((-1,-2)),grid[:,:,8:,5:].sum((-1,-2))],-1)
  yy=torch.arange(12,device=sel.device,dtype=sel.dtype).repeat_interleave(10)/11
  xx=torch.arange(10,device=sel.device,dtype=sel.dtype).repeat(12)/9
  fields=[features['world_mass'][layers].mean(-1),features['world_conditional_entropy'][layers].mean(-1),*(cam[...,i] for i in range(3)),sel.max(-1).values,(sel*xx).sum(-1),(sel*yy).sum(-1)]
  stats=torch.stack(fields,-1)
  embeddings=[]
  for j,l in enumerate(layers):
   v=values[l][0].float().reshape(120,model.mot.num_heads,-1).permute(1,0,2)
   embeddings.append(torch.einsum('ht,htd->hd',joint[j],v).reshape(-1))
  return cpu(stats),cpu(torch.stack(embeddings))
 rows=read(ROOT/'COHORT.json')['rows'];started=time.monotonic();validated=False
 with torch.inference_mode():
  for idx,row in enumerate(rows):
   dest=ROOT/'features'/row['state_id'];receipt=dest/'COMPLETE.json'
   if receipt.exists():
    rec=read(receipt);assert rec['input_sha256']==row['current']['sha256']
    for p,h in rec['files'].items():assert sha(p)==h
    continue
   dest.mkdir(exist_ok=True)
   image,proprio,prompt,seed,digest=input_arrays(row['current']);types=row['current']['dtypes']
   kw=dict(prompt=prompt,input_image=torch.from_numpy(image).to('cuda',getattr(torch,types['input_image'].split('.')[-1])),proprio=torch.from_numpy(proprio).to('cuda',getattr(torch,types['proprio'].split('.')[-1])),seed=seed,action_horizon=32,num_inference_steps=10,sigma_shift=5.,rand_device='cpu',tiled=False,compile_action_infer=False)
   infer(**kw);args=capture.args
   # This hook observes one already-required30-block native first step.
   with ActionReadCapture(model) as ac:pred=run_first_action_step(model,args)
   att=ac.readout()['features'];early_att,early_read=pack_attention(att,args[4]);del ac,att
   if not validated:
    assert torch.equal(pred,run_first_action_step(model,args))
   initial=cpu(args[0]);first_clean=initial-cpu(pred)
   obs.reset();a_full=rt.array(full(*args));sim,norm,first_residual=obs.finish()
   if not validated:
    np.testing.assert_array_equal(a_full,rt.array(rt.ActionLoop(model)(*args)))
    write(ROOT/'features/TRACE_CHECK.json',dict(native_first_step_hook_exact=True,full_observer_exact=True,validation_extra_action_blocks=330));validated=True
   lowobs.reset();a97=rt.array(low(*args));a165=rt.array(high(*args))
   second=np.stack(lowobs.second);den=np.maximum(np.linalg.norm(second,axis=1),1e-12)
   prefix=np.stack([np.sum(first_residual*second,axis=1)/(np.maximum(np.linalg.norm(first_residual,axis=1),1e-12)*den),np.linalg.norm(second-first_residual,axis=1)/den,np.linalg.norm(second,axis=1)/np.maximum(np.linalg.norm(first_residual,axis=1),1e-12)],-1)
   errors97=np.zeros((10,30));cos97=np.ones((10,30));anchor=np.zeros(30,dtype=int)
   for t in range(10):
    anchor[~bank[97][t]]=t
    cs=sim[np.arange(30),anchor,t];nt=norm[:,t];na=norm[np.arange(30),anchor]
    errors97[t]=np.sqrt(np.maximum(nt**2+na**2-2*nt*na*cs,0))/np.maximum(nt,1e-12);cos97[t]=cs
   saved=read(row['source97']['path'])['plans'][0]
   source_action=np.asarray(saved['action'],dtype=np.float32).reshape(32,14) if 'action' in saved else None
   sourcehigh=None
   if row['upgrade_source']:
    u=read(row['upgrade_source']['path']);assert u['plans'][0]['budget']==165;sourcehigh=np.asarray(u['plans'][0]['action'],np.float32).reshape(32,14)
   scalar=dict(mean_cosine=float(sim[:,tri].mean(dtype=np.float64)),adjacent_cosine=float(np.diagonal(sim,offset=1,axis1=1,axis2=2).mean(dtype=np.float64)),masked97_cosine=float(cos97[bank[97]].mean()),reuse97_relative_error=float(errors97[bank[97]].mean()),rmse97_full=rt.errors(a97,a_full)['rmse8'],rmse165_full=rt.errors(a165,a_full)['rmse8'],rmse97_165=rt.errors(a97,a165)['rmse8'])
   scalar['rmse_improvement']=scalar['rmse97_full']-scalar['rmse165_full']
   drift97=rt.errors(a97,source_action) if source_action is not None else None;drift165=rt.errors(a165,sourcehigh) if sourcehigh is not None else None
   arrays=dict(cosine=sim,norms=norm,reuse97_relative_error=errors97,reuse97_cosine=cos97,early_attention=early_att,early_world_read=early_read,early_prefix33=prefix,first_clean=first_clean.reshape(32,14),prefix_hidden=lowobs.first_hidden,action97=a97,action165=a165,action_full=a_full,proprio=proprio.reshape(-1))
   assert all(np.isfinite(v).all() for v in arrays.values())
   with (dest/'DATA.tmp').open('wb') as f:np.savez_compressed(f,**arrays)
   (dest/'DATA.tmp').replace(dest/'DATA.npz')
   write(dest/'METRICS.json',dict(state_id=row['state_id'],task=row['task'],scene_id=row['scene_id'],scalars=scalar,replay97=drift97,replay165=drift165,source97_action_vector_available=source_action is not None,source97_action_sha256=saved['action_sha256'],input_sha256=digest,observed_action_blocks=592,feature_boundaries=dict(early_attention=30,early_prefix33=33,first_clean=30,action97=97,full_cosine=300),note='All scalar action errors in normalized model coordinates; Full output is reference not expert ground truth. Replay drift is recorded, source labels remain compiled-rollout labels.'))
   write(receipt,dict(input_sha256=row['current']['sha256'],manifest_sha256=sha(ROOT/'MANIFEST.json'),files={str(p):sha(p) for p in [dest/'DATA.npz',dest/'METRICS.json']}))
   write(ROOT/'jobs/PROGRESS.json',dict(phase='feature_collection',completed=idx+1,total=len(rows),state=row['state_id'],elapsed_s=round(time.monotonic()-started)));print('FEATURES',idx+1,len(rows),row['state_id'],flush=True)
   capture.args=None;del args,kw,arrays,pred,second,first_residual
 write(ROOT/'features/COMPLETE.json',dict(states=len(rows),status='complete',source_rollouts_unchanged=True))
if __name__=='__main__':
 try:main()
 except BaseException as e:write(ROOT/'jobs/FAILURE.json',dict(phase='collection',error=repr(e),traceback=traceback.format_exc()));raise
