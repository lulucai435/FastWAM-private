"""Online-available signals and isolated offline sensitivity interventions."""
import numpy as np
import torch
from runtime import ActionLoop
from online_runtime import metric_tensor

def group_rms(x,groups=8):
    return torch.stack([part.float().square().mean().sqrt() for part in torch.tensor_split(x,groups,dim=-1)])

class Observer:
    def __init__(self,pair=(0,1),patch=None):self.pair=pair;self.entries={};self.patch=patch;self.patch_calls=0;self.actual_delta=None
    def __call__(self,step,layer,before,after,residual,skip):
        if step in self.pair and layer<3:
            self.entries[step,layer]=(after.detach().clone(),residual.detach().clone())
        if self.patch is not None and (step,layer)==(1,self.patch['layer']):
            assert not skip
            delta=self.patch['delta'].to(after.device)
            changed=(after.float()+self.patch['sign']*delta).to(after.dtype)
            self.actual_delta=(changed.float()-after.float()).clone()
            after.copy_(changed);self.patch_calls+=1
    def features(self):
        h0,r0=zip(*(self.entries[self.pair[0],l] for l in range(3)))
        h1,r1=zip(*(self.entries[self.pair[1],l] for l in range(3)))
        probe=metric_tensor(h0,r0,h1,r1)
        drift=torch.stack([torch.stack([group_rms(h1[l]-h0[l]),group_rms(r1[l]-r0[l])]) for l in range(3)])
        return probe,drift

def world_signal(vk,vv):
    # Deterministic signed channel compression preserves more than a single norm.
    parts=[]
    for layer in (2,14,29):
        for cache in (vk,vv):
            t=cache[layer].float().reshape(-1,cache[layer].shape[-1])
            idx=torch.arange(t.shape[-1],device=t.device)
            sign=torch.where((idx*1103515245+12345)%65537<32768,1.,-1.)
            z=torch.stack([(v*sign[a:a+v.shape[-1]]).sum(-1)/(v.shape[-1]**.5)
                for a,v in _channel_parts(t,32)],dim=-1)
            parts.extend([p.mean(0) for p in torch.tensor_split(z,4,dim=0)])
            parts.append(z.std(0,unbiased=False))
    return torch.cat(parts)

def _channel_parts(x,n):
    start=0
    for t in torch.tensor_split(x,n,dim=-1):
        assert t.shape[-1]>0
        yield start,t
        start+=t.shape[-1]

def action_signal(clean):
    assert len(clean)==2
    a,b=clean;d=(b-a)[0,:8].float()
    return torch.cat([d.flatten(),d.square().mean(0).sqrt(),a[0,:8].float().mean(0),b[0,:8].float().mean(0)])

class SignalLoop(ActionLoop):
    def __init__(self,model,mask,observer=None):
        super().__init__(model,mask=mask,observer=observer)
        self.clean=[]
    def __call__(self,latents,context,context_mask,vk,vv,mask,ts,ds):
        cache=[None]*30;self.clean=[]
        for step,(t,delta) in enumerate(zip(ts,ds)):
            self.current_step=step
            pred,cache=self.steps[self.mask[step]](latents,t.unsqueeze(0).to(latents.dtype),context,context_mask,vk,vv,mask,cache)
            if step<2:
                sigma=t.float()/float(self.model.infer_action_scheduler.num_train_timesteps)
                self.clean.append((latents.float()-sigma*pred.float()).detach().clone())
            latents=self.model.infer_action_scheduler.step(pred,delta,latents)
        return latents

class Capture:
    def __init__(self,model):self.model=model;self.args=None
    def __call__(self,*args):
        self.args=args
        return ActionLoop(self.model)(*args)

def sensitivity_delta(hidden,group,seed):
    gen=torch.Generator(device=hidden.device).manual_seed(seed)
    d=torch.zeros_like(hidden,dtype=torch.float32)
    indices=torch.tensor_split(torch.arange(hidden.shape[-1],device=hidden.device),8)[group]
    scale=hidden.float().square().mean().sqrt().clamp_min(1e-6)*.02
    shape=(*hidden.shape[:-1],len(indices))
    signs=torch.randint(0,2,shape,generator=gen,device=hidden.device).float()*2-1
    d[...,indices]=signs*scale
    return d,indices
