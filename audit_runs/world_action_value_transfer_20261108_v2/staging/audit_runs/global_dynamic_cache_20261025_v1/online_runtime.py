"""Prefix/continuation CUDA Graphs. No action prefix is evaluated twice."""
import torch
from runtime import ActionLoop
from legacy_runtime import GraphLoop

FEATURE_NAMES=tuple(f'probe_l{l}_{kind}_{metric}' for l in range(3)
    for kind in ('hidden','residual') for metric in ('rel_l1','cos_distance','rms'))+('probe_score',)


def metric_tensor(h0,r0,h1,r1):
    values=[];relatives=[]
    for l in range(3):
        for kind in (0,1):
            a=(h0 if kind==0 else r0)[l].float()
            b=(h1 if kind==0 else r1)[l].float()
            rel=(b-a).abs().mean()/a.abs().mean().clamp_min(1e-8)
            cos=1-torch.nn.functional.cosine_similarity(a.flatten(),b.flatten(),dim=0)
            values.extend((rel,cos,a.square().mean().sqrt()))
            if kind==0:relatives.append(rel)
    values.append(torch.stack(relatives).mean())
    return torch.stack(values)


class Segments:
    def __init__(self,model,compiled=True):
        self.model=model;self.compiled=compiled
        self.factory=ActionLoop(model,mask=[[False]*30 for _ in range(10)],compiled=False)
        self.steps={};self.tails={}
        self.first=self.compile(self.make_first())
        self.second=self.compile(self.make_second())
        self.metrics=self.compile(metric_tensor)

    def compile(self,fn):
        return torch.compile(fn,fullgraph=True,dynamic=False,options={'triton.cudagraphs':False}) if self.compiled else fn

    def segment(self,start,end,row,observe=False):
        model=self.model;mot=model.mot;expert=model.action_expert
        from fastwam.models.wan22.mot import flash_attention
        def run(x,t_mod,ctx,ctx_mask,freqs,vk,vv,mask,cache):
            updated=list(cache);hidden=[];residuals=[]
            for layer in range(start,end):
                before=x
                if row[layer]:
                    residual=cache[layer];x=x+residual
                else:
                    block=expert.blocks[layer]
                    q,k,v,residual_x,gate,shift,scale,mlp_gate,_=mot._build_expert_attention_io(
                        expert=expert,block=block,x=x,freqs=freqs,t_mod=t_mod)
                    mixed=flash_attention(q=q,k=torch.cat([vk[layer],k],dim=1),
                        v=torch.cat([vv[layer],v],dim=1),num_heads=mot.num_heads,
                        ctx_mask=mask.to(device=q.device))
                    x=mot._apply_expert_post_block_tensor(block=block,residual_x=residual_x,
                        mixed_attn_out=mixed,gate_msa=gate,shift_mlp=shift,scale_mlp=scale,
                        gate_mlp=mlp_gate,context=ctx,context_mask=ctx_mask)
                    residual=x-before
                updated[layer]=residual
                if observe and layer<3:
                    hidden.append(x);residuals.append(residual)
            return x,tuple(updated),tuple(hidden),tuple(residuals)
        return run

    def make_first(self):
        expert=self.model.action_expert
        segment=self.segment(0,30,(False,)*30,True)
        def first(latents,context,context_mask,vk,vv,mask,timestep):
            x,_t,t_mod,ctx,cm,freqs=expert.prepare(action_tokens=latents,timestep=timestep,
                context=context,context_mask=context_mask)
            x,cache,h,r=segment(x,t_mod,ctx,cm,freqs,vk,vv,mask,(x,)*30)
            return expert.post(x),cache,h,r
        return first

    def make_second(self):
        expert=self.model.action_expert
        segment=self.segment(0,3,(False,)*30,True)
        def second(latents,context,context_mask,vk,vv,mask,timestep,cache):
            x,_t,t_mod,ctx,cm,freqs=expert.prepare(action_tokens=latents,timestep=timestep,
                context=context,context_mask=context_mask)
            x,cache,h,r=segment(x,t_mod,ctx,cm,freqs,vk,vv,mask,cache)
            return x,t_mod,ctx,cm,freqs,cache,h,r
        return second

    def prefix(self,latents,context,context_mask,vk,vv,mask,ts,ds):
        t0=ts[0].unsqueeze(0).to(dtype=latents.dtype,device=self.model.device)
        pred,cache,h0,r0=self.first(latents,context,context_mask,vk,vv,mask,t0)
        latents=self.model.infer_action_scheduler.step(pred,ds[0],latents)
        t1=ts[1].unsqueeze(0).to(dtype=latents.dtype,device=self.model.device)
        x,tm,ctx,cm,freqs,cache,h1,r1=self.second(latents,context,context_mask,vk,vv,mask,t1,cache)
        features=self.metrics(h0,r0,h1,r1)
        return latents,x,tm,ctx,cm,freqs,cache,features

    def suffix(self,mask):
        mask=tuple(tuple(row) for row in mask)
        assert not any(mask[0]) and not any(mask[1][:3])
        expert=self.model.action_expert
        row=mask[1]
        if row not in self.tails:
            segment=self.segment(3,30,row)
            def tail(x,tm,ctx,cm,freqs,vk,vv,am,cache):
                x,cache,_,_=segment(x,tm,ctx,cm,freqs,vk,vv,am,cache)
                return expert.post(x),cache
            self.tails[row]=self.compile(tail)
        tail=self.tails[row]
        for row in mask[2:]:
            if row not in self.steps:self.steps[row]=self.compile(self.factory.make_step(row))
        def suffix(state,context,context_mask,vk,vv,am,ts,ds):
            latents,x,tm,ctx,cm,freqs,cache=state
            pred,cache=tail(x,tm,ctx,cm,freqs,vk,vv,am,cache)
            latents=self.model.infer_action_scheduler.step(pred,ds[1],latents)
            for step in range(2,10):
                t=ts[step].unsqueeze(0).to(dtype=latents.dtype,device=self.model.device)
                pred,cache=self.steps[mask[step]](latents_action=latents,timestep_action=t,
                    context=context,context_mask=context_mask,video_cache_k=vk,video_cache_v=vv,
                    action_attention_mask=am,cache=cache)
                latents=self.model.infer_action_scheduler.step(pred,ds[step],latents)
            return latents
        return suffix


class PrefixProbe:
    def __init__(self,model,compiled=True):
        self.segments=Segments(model,compiled)
        self.graph=GraphLoop(self.segments.prefix) if compiled else self.segments.prefix
        self.last_features=None

    def __call__(self,*args):
        state=self.graph(*args)
        self.last_features=state[-1].float().cpu().numpy().copy()
        return state


class OnlineRouter:
    def __init__(self,model,schedules,selector,compiled=True):
        self.probe=PrefixProbe(model,compiled)
        self.suffixes={}
        for b,plan in schedules.items():
            fn=self.probe.segments.suffix(plan['mask'])
            self.suffixes[int(b)]=GraphLoop(fn) if compiled else fn
        self.selector=selector;self.tolerance=.005;self.force_budget=None
        self.last_budget=None;self.last_features=None

    def __call__(self,*args):
        state=self.probe(*args)
        self.last_features=self.probe.last_features
        chosen=self.selector(self.last_features,self.tolerance)
        # The randomized control pays the same feature/decision work before override.
        self.last_budget=chosen if self.force_budget is None else self.force_budget
        return self.suffixes[self.last_budget](state[:-1],*args[1:])

    def freeze(self):
        self.probe.graph.allow_capture=False
        for graph in self.suffixes.values():graph.allow_capture=False

    def capture_counts(self):
        return dict(prefix=self.probe.graph.capture_count,
            suffix={str(k):v.capture_count for k,v in self.suffixes.items()})
