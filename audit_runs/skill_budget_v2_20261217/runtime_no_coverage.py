"""Explicit-mask whole-block runtime; tracing is forbidden in compiled execution."""
import torch
from legacy_runtime import ActionLoop as LegacyLoop, GraphLoop, TimedLoop, adapt_infer
import numpy as np

def validate_mask(mask):
    a=np.asarray(mask)
    assert a.shape==(10,30) and a.dtype==bool
    assert not a[0].any(), 'First step must initialize every layer cache'
    return tuple(tuple(bool(x) for x in row) for row in a)



class ActionLoop(LegacyLoop):
    def __init__(self, model, mask=None, compiled=False, observer=None):
        self.model=model
        self.variant='full' if mask is None else 'cached'
        self.mask=validate_mask(mask) if mask is not None else tuple((False,)*30 for _ in range(10))
        self.compiled=compiled
        self.observer=observer
        self.current_step=-1
        self.compile_options={'triton.cudagraphs':False}
        self.steps={}
        assert observer is None or not compiled
        if mask is None and observer is None:
            fn=model._denoise_action_with_video_cache
            self.full_step=torch.compile(fn,fullgraph=True,dynamic=False,options=self.compile_options) if compiled else fn
        else:
            self.variant='cached'
            for row in sorted(set(self.mask)):
                fn=self.make_step(row)
                self.steps[row]=torch.compile(fn,fullgraph=True,dynamic=False,options=self.compile_options) if compiled else fn

    def make_step(self,row):
        model=self.model
        mot,expert=model.mot,model.action_expert
        observer=self.observer
        from fastwam.models.wan22.mot import flash_attention

        def step(latents_action,timestep_action,context,context_mask,
                 video_cache_k,video_cache_v,action_attention_mask,cache):
            x,_t,t_mod,ctx,ctx_mask,freqs=expert.prepare(action_tokens=latents_action,
                timestep=timestep_action,context=context,context_mask=context_mask)
            updated=[]
            for layer,skip in enumerate(row):
                before=x
                if skip:
                    residual=cache[layer]
                    x=x+residual
                else:
                    block=expert.blocks[layer]
                    q,k,v,residual_x,gate,shift,scale,mlp_gate,_=mot._build_expert_attention_io(
                        expert=expert,block=block,x=x,freqs=freqs,t_mod=t_mod)
                    mixed=flash_attention(q=q,k=torch.cat([video_cache_k[layer],k],dim=1),
                        v=torch.cat([video_cache_v[layer],v],dim=1),num_heads=mot.num_heads,
                        ctx_mask=action_attention_mask.to(device=q.device))
                    x=mot._apply_expert_post_block_tensor(block=block,residual_x=residual_x,
                        mixed_attn_out=mixed,gate_msa=gate,shift_mlp=shift,scale_mlp=scale,
                        gate_mlp=mlp_gate,context=ctx,context_mask=ctx_mask)
                    residual=x-before
                updated.append(residual)
                if observer is not None:
                    observer(self.current_step,layer,before,x,residual,skip)
            return expert.post(x),updated
        return step

    def __call__(self,latents,context,context_mask,vk,vv,mask,ts,ds):
        cache=[None]*self.model.mot.num_layers
        for step,(t,delta) in enumerate(zip(ts,ds)):
            if self.observer is not None:
                self.current_step=step
            timestep=t.unsqueeze(0).to(dtype=latents.dtype,device=self.model.device)
            kwargs=dict(latents_action=latents,timestep_action=timestep,context=context,
                context_mask=context_mask,video_cache_k=vk,video_cache_v=vv,action_attention_mask=mask)
            if self.variant=='full':
                pred=self.full_step(**kwargs)
            else:
                pred,cache=self.steps[self.mask[step]](**kwargs,cache=cache)
            latents=self.model.infer_action_scheduler.step(pred,delta,latents)
        return latents


class TraceCollector:
    def __init__(self):
        self.entries={}

    def __call__(self,step,layer,before,after,residual,skip):
        assert (step,layer) not in self.entries
        assert before.shape==after.shape==residual.shape
        assert before.dtype==after.dtype==residual.dtype==torch.bfloat16
        assert before.device==after.device==residual.device
        # Capture only in diagnostic inference; never retain graph-owned aliases.
        self.entries[step,layer]=tuple(x.detach().clone() for x in (before,after,residual))

    def finish(self):
        assert len(self.entries)==300
        return {name:torch.stack([torch.stack([self.entries[t,l][i] for l in range(30)])
                    for t in range(10)]).cpu()
                for i,name in enumerate(['input','output','residual'])}
