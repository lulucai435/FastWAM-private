"""Prefix-only online candidates and an explicitly offline single-site intervention."""
import numpy as np
import torch
from experiment import PREFIX_LAYERS,PATCH_SITE

class Observer:
    def __init__(self,patch=None):
        self.entries={};self.prefix={};self.target=None;self.patch=patch;self.patch_calls=0
    def __call__(self,step,layer,before,after,residual,skip):
        if step<2 and layer<3:
            self.entries[step,layer]=(after.detach().clone(),residual.detach().clone())
        if step==0 and layer in PREFIX_LAYERS:self.prefix[layer]=after.detach().float().cpu().numpy().copy()[0]
        if (step,layer)==PATCH_SITE:
            self.target=after.detach().float().cpu().numpy().copy()[0]
            if self.patch is not None:
                # Stream-only intervention: residual was already computed and appended
                # by ActionLoop, and is a distinct tensor. Do not change its cache entry.
                assert after.data_ptr()!=residual.data_ptr()
                changed=self.patch(after.detach().clone())
                assert changed.shape==after.shape and torch.isfinite(changed).all()
                after.copy_(changed);self.patch_calls+=1
    def features(self):
        from online_runtime import metric_tensor
        h0,r0=zip(*(self.entries[0,l] for l in range(3)))
        h1,r1=zip(*(self.entries[1,l] for l in range(3)))
        f=metric_tensor(h0,r0,h1,r1).float().cpu().numpy().copy()
        return np.stack([self.prefix[l] for l in PREFIX_LAYERS]),f

def energy_match(delta,reference):
    """Match each token's perturbation norm; exactly zero for zero reference."""
    norm=torch.linalg.vector_norm(delta,dim=-1,keepdim=True)
    target=torch.linalg.vector_norm(reference,dim=-1,keepdim=True)
    # A zero projection cannot be rescaled; retain zero and report it in diagnostics.
    return delta*(target/norm.clamp_min(1e-12))

def quantized_energy_match(current,delta,reference_actual,iterations=6):
    """Approximate matching after BF16 rounding; retain and report actual residual mismatch."""
    target=torch.linalg.vector_norm(reference_actual,dim=-1,keepdim=True)
    direction=energy_match(delta,reference_actual)
    best=current.clone();error=target.clone();factor=torch.ones_like(target)
    for _ in range(iterations):
        candidate=(current.float()+direction*factor).to(current.dtype)
        actual=(candidate.float()-current.float()).norm(dim=-1,keepdim=True)
        diff=(actual-target).abs();better=diff<error
        best=torch.where(better,candidate,best);error=torch.minimum(error,diff)
        factor=(factor*(target/actual.clamp_min(1e-12)).clamp(.5,2.)).clamp(.125,8.)
    return best
