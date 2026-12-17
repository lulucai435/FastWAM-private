"""Observe early and final denoising world reads on the same fixed97 path."""
import importlib.util, time, traceback
import numpy as np
from io_utils import ROOT,AUD,read,write,sha,verify

SOURCE=AUD/'plan1_value_discovery_20261122_v2'

def main():
 verify()
 spec=importlib.util.spec_from_file_location('frontier_rt',AUD/'corrected_budget_frontier_20261108_v1/run_experiment.py')
 rt=importlib.util.module_from_spec(spec);spec.loader.exec_module(rt);rt.import_runtime()
 torch=rt.torch;torch.set_num_threads(8);assert torch.cuda.is_available()
 from action_probe import attention_readout
 from video_policy import PromptCache
 from world_io import input_arrays
 (ROOT/'features/runtime').mkdir(parents=True,exist_ok=True)
 model,meta=rt.load_model(ROOT/'features/runtime');model.encode_prompt=PromptCache(model.encode_prompt)
 write(ROOT/'features/RUNTIME.json',meta)
 def cpu(x):return x.detach().float().cpu().numpy().copy()
 class Capture:
  def __call__(self,*args):self.args=args;return args[0]
 capture=Capture();infer=rt.adapt_infer(model,capture)
 mask=next(a['mask'] for a in read(ROOT/'SCHEDULES.json')['arms'] if a['calls']==97)
 assert not any(mask[0]) and not any(mask[9])
 visits=[]
 def observer(t,l,before,after,residual,skip):visits.append((t,l,bool(skip)))
 low=rt.ActionLoop(model,mask=mask,observer=observer)
 layer_ids={id(b):i for i,b in enumerate(model.action_expert.blocks)}
 layers=[2,14,29]
 def pack(feats,values):
  sel=torch.stack([f['world_conditional_weights_by_head'] for f in feats])
  joint=torch.stack([f['world_weights_by_head'] for f in feats])
  grid=sel.reshape(3,sel.shape[1],12,10)
  cam=torch.stack([grid[:,:,:8,:].sum((-1,-2)),grid[:,:,8:,:5].sum((-1,-2)),grid[:,:,8:,5:].sum((-1,-2))],-1)
  yy=torch.arange(12,device=sel.device,dtype=sel.dtype).repeat_interleave(10)/11
  xx=torch.arange(10,device=sel.device,dtype=sel.dtype).repeat(12)/9
  fields=[torch.stack([f['world_mass'].mean(-1) for f in feats]),torch.stack([f['world_conditional_entropy'].mean(-1) for f in feats]),*(cam[...,i] for i in range(3)),sel.max(-1).values,(sel*xx).sum(-1),(sel*yy).sum(-1)]
  embeddings=[]
  for j,l in enumerate(layers):
   v=values[l][0].float().reshape(120,model.mot.num_heads,-1).permute(1,0,2)
   embeddings.append(torch.einsum('ht,htd->hd',joint[j],v).reshape(-1))
  pattern=torch.stack([f['world_conditional_weights_by_query'] for f in feats])
  return cpu(torch.stack(fields,-1)),cpu(torch.stack(embeddings)),cpu(pattern)
 rows=read(ROOT/'COHORT.json')['rows'];started=time.monotonic();validated=False
 with torch.inference_mode():
  for idx,row in enumerate(rows):
   dest=ROOT/'features'/row['state_id'];receipt=dest/'COMPLETE.json'
   if receipt.exists():
    rec=read(receipt);assert rec['input_sha256']==row['current']['sha256'] and rec['manifest_sha256']==sha(ROOT/'MANIFEST.json')
    for p,h in rec['files'].items():assert sha(p)==h
    continue
   dest.mkdir(exist_ok=True)
   image,proprio,prompt,seed,digest=input_arrays(row['current']);types=row['current']['dtypes']
   kw=dict(prompt=prompt,input_image=torch.from_numpy(image).to('cuda',getattr(torch,types['input_image'].split('.')[-1])),proprio=torch.from_numpy(proprio).to('cuda',getattr(torch,types['proprio'].split('.')[-1])),seed=seed,action_horizon=32,num_inference_steps=10,sigma_shift=5.,rand_device='cpu',tiled=False,compile_action_infer=False)
   infer(**kw);args=capture.args;native=model.mot._build_expert_attention_io;captured={};visits.clear()
   def build(*a,**kw):
    result=native(*a,**kw)
    assert not a,'Expected runtime keyword API'
    l=layer_ids[id(kw['block'])];t=low.current_step
    if t in (0,9) and l in layers:
     assert (t,l) not in captured
     captured[t,l]=(result[0][:,:8].detach().clone(),result[1].detach().clone())
    return result
   model.mot._build_expert_attention_io=build
   try:a97=rt.array(low(*args))
   finally:model.mot._build_expert_attention_io=native
   assert len(visits)==300 and sum(not v[2] for v in visits)==97 and len(captured)==6
   assert all((t,l)==divmod(i,30) and s==bool(mask[t][l]) for i,(t,l,s) in enumerate(visits))
   if not validated:
    np.testing.assert_array_equal(a97,rt.array(rt.ActionLoop(model,mask=mask)(*args)))
    write(ROOT/'features/TRACE_CHECK.json',dict(hook_output_exact=True,observed_fresh_blocks=97,validation_extra_action_blocks=97,captured_steps_zero_based=[0,9],layers_zero_based=layers));validated=True
   arrays={'action97':a97}
   for t,prefix in [(0,'early'),(9,'late')]:
    feats=[attention_readout(*captured[t,l],args[3][l],args[5],int(model.mot.num_heads)) for l in layers]
    att,world,pattern=pack(feats,args[4]);arrays[prefix+'_attention']=att;arrays[prefix+'_world_read']=world;arrays[prefix+'_query_pattern']=pattern
   prior=SOURCE/'features'/row['state_id'];rec=read(prior/'COMPLETE.json')
   for p,h in rec['files'].items():assert sha(p)==h
   with np.load(prior/'DATA.npz') as old:
    np.testing.assert_array_equal(a97,old['action97'])
    np.testing.assert_array_equal(arrays['early_attention'],old['early_attention'])
    np.testing.assert_array_equal(arrays['early_world_read'],old['early_world_read'])
   assert all(np.isfinite(v).all() for v in arrays.values())
   with (dest/'DATA.tmp').open('wb') as f:np.savez_compressed(f,**arrays)
   (dest/'DATA.tmp').replace(dest/'DATA.npz')
   write(receipt,dict(input_sha256=digest,manifest_sha256=sha(ROOT/'MANIFEST.json'),source_eager_action_and_early_features_exact=True,files={str(dest/'DATA.npz'):sha(dest/'DATA.npz')}))
   write(ROOT/'jobs/PROGRESS.json',dict(phase='feature_collection',completed=idx+1,total=len(rows),state=row['state_id'],elapsed_s=round(time.monotonic()-started)))
   print('FEATURES',idx+1,len(rows),row['state_id'],flush=True)
   capture.args=None;del args,kw,captured,arrays,feats
 write(ROOT/'features/COMPLETE.json',dict(states=len(rows),status='complete',new_rollouts=0))
if __name__=='__main__':
 try:main()
 except BaseException as e:write(ROOT/'jobs/FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
