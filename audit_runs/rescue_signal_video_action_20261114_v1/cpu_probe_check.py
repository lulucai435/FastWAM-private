import sys,types,json,math
import torch
import torch.nn.functional as F
sys.path.insert(0,'/data/code/FastWAM/audit_runs/rescue_signal_video_action_20261114_v1')
from action_probe import ActionReadCapture,run_first_action_step,attention_readout

torch.manual_seed(9);torch.set_num_threads(1)
expert=types.SimpleNamespace(blocks=[types.SimpleNamespace(index=i) for i in range(30)])
class Mot:
 num_layers=30;num_heads=2
 def __init__(self):self.calls=0
 def _build_expert_attention_io(self,expert,block,x,freqs,t_mod):
  self.calls+=1
  return x*.2+.001*block.index,x*.3+.002*block.index,x*.5,x,t_mod,t_mod,t_mod,t_mod,False
 def _forward_action_with_video_cache_tensor_core(self,action_tokens,action_freqs,action_t_mod,action_context,action_context_mask,video_cache_k,video_cache_v,action_attention_mask,capture_pooled_features):
  x=action_tokens
  for block in expert.blocks:
   q,k,v,*_=self._build_expert_attention_io(expert=expert,block=block,x=x,freqs=action_freqs,t_mod=action_t_mod)
   split=lambda z:z.reshape(1,z.shape[1],2,4).transpose(1,2)
   mixed=F.scaled_dot_product_attention(split(q),split(torch.cat((video_cache_k[block.index],k),1)),split(torch.cat((video_cache_v[block.index],v),1)),attn_mask=action_attention_mask)
   mixed=mixed.transpose(1,2).reshape(1,32,8)
   x=(x+.01*mixed).to(x.dtype)
  return x,[]
class Model:
 def __init__(self):self.mot=Mot();self.action_expert=expert;self.infer_action_scheduler=types.SimpleNamespace(num_train_timesteps=1000)
 def _denoise_action_with_video_cache(self,latents_action,timestep_action,context,context_mask,video_cache_k,video_cache_v,action_attention_mask):
  x,_=self.mot._forward_action_with_video_cache_tensor_core(action_tokens=latents_action[...,:8],action_freqs=None,action_t_mod=timestep_action,action_context=context,action_context_mask=context_mask,video_cache_k=video_cache_k,video_cache_v=video_cache_v,action_attention_mask=action_attention_mask,capture_pooled_features=False)
  return F.pad(x,(0,6))
model=Model();dtype=torch.bfloat16
keys=tuple(torch.randn(1,120,8,dtype=dtype) for _ in range(30));values=tuple(torch.randn_like(v) for v in keys)
mask=torch.ones(32,152,dtype=torch.bool);mask[:8,0]=False
args=(torch.randn(1,32,14,dtype=dtype),torch.ones(1,2,8),torch.ones(1,2,dtype=torch.bool),keys,values,mask,torch.linspace(1000,100,10).to(dtype),torch.full((10,),-.1,dtype=dtype))
methods=(model._denoise_action_with_video_cache,model.mot._forward_action_with_video_cache_tensor_core,model.mot._build_expert_attention_io)
watch=(args[0],*keys,*values,mask);before=[v.clone() for v in watch]
baseline=run_first_action_step(model,args);model.mot.calls=0
with ActionReadCapture(model) as cap:prediction=run_first_action_step(model,args)
assert model.mot.calls==30 and torch.equal(prediction,baseline)
assert methods==(model._denoise_action_with_video_cache,model.mot._forward_action_with_video_cache_tensor_core,model.mot._build_expert_attention_io)
before_read_calls=model.mot.calls;r=cap.readout();f=r['features']
assert model.mot.calls==before_read_calls
assert f['world_weights'].shape==(30,120) and f['world_mass'].shape==(30,2,8)
assert torch.count_nonzero(f['world_weights'][:,0])==0
assert torch.allclose(f['world_weights'].sum(-1),f['world_mass'].mean((1,2)),atol=1e-7)
assert torch.allclose(f['world_conditional_weights'].sum(-1),torch.ones(30),atol=1e-6)
assert all(torch.equal(a,b) for a,b in zip(watch,before))
assert all(torch.isfinite(v).all() for v in f.values())
# A deliberately heterogeneous joint mass distinguishes the required order.
q=torch.randn(1,8,8)*1.5;ka=torch.randn(1,32,8)*2;kw=torch.randn(1,120,8)
one=attention_readout(q,ka,kw,mask,2)
split=lambda z:z.reshape(1,z.shape[1],2,4).transpose(1,2)[0]
logits=split(q)@torch.cat((split(kw),split(ka)),1).transpose(-1,-2)/2
logits=logits.masked_fill(~mask[:8][None],-torch.inf)
p=logits.softmax(-1)[...,:120]; expected=(p/p.sum(-1,keepdim=True)).mean((0,1))
assert torch.equal(one['world_conditional_weights'],expected)
wrong=p.mean((0,1));wrong=wrong/wrong.sum()
order_gap=float((expected-wrong).abs().max());assert order_gap>1e-5,order_gap
# Boolean and additive masks reproduce each other; head-specific masking works.
additive=torch.where(mask,torch.tensor(0.),torch.tensor(-torch.inf))
a=attention_readout(q,ka,kw,additive,2)
assert torch.equal(a['world_weights'],one['world_weights'])
headmask=mask[None,None].expand(1,2,32,152).clone();headmask[:,0,:8,1]=False
hm=attention_readout(q,ka,kw,headmask,2)
assert float(hm['world_weights_by_head'][0,1])==0
# Any native-path failure must restore all three methods.
try:
 with ActionReadCapture(model) as bad:
  run_first_action_step(model,args)
  run_first_action_step(model,args)
except RuntimeError:pass
else:raise AssertionError('Second native step must fail')
assert methods==(model._denoise_action_with_video_cache,model.mot._forward_action_with_video_cache_tensor_core,model.mot._build_expert_attention_io)
badargs=list(args);badargs[6]=args[6].clone();badargs[6][0]=500
try:run_first_action_step(model,badargs)
except ValueError:pass
else:raise AssertionError('Noninitial sigma must fail')
print(json.dumps({'native_noop_exact':True,'captured_native_blocks':30,'readout_extra_blocks':0,'restore_on_error':True,'masked_world_zero':True,'world_mass_consistent':True,'queryhead_first_conditioning_gap_from_wrong_order':order_gap,'inputs_unchanged':True,'fields':{k:list(v.shape) for k,v in f.items()}}))
