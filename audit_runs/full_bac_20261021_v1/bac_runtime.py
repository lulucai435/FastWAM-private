"""FastWAM BAC port. Static per-submodule schedules; local per-chunk cache.

Cache the actual additive branch, including its timestep gate, without
subtracting BF16 hidden states. Fresh path preserves native operation order.
"""
import numpy as np
import torch


class BACLoop:
    def __init__(self, model, mask=None, compiled=False, observer=None):
        self.model = model
        a = np.zeros((10,90),dtype=bool) if mask is None else np.asarray(mask)
        assert a.shape == (10,90) and a.dtype == bool and not a[0].any()
        self.mask = tuple(tuple(bool(v) for v in row) for row in a)
        self.observer, self.current_step = observer, -1
        assert observer is None or not compiled
        self.compile_options = {'triton.cudagraphs':False}
        self.steps = {}
        for row in sorted(set(self.mask)):
            fn = self.make_step(row)
            self.steps[row] = torch.compile(fn, fullgraph=True, dynamic=False,
                options=self.compile_options) if compiled else fn

    def make_step(self, row):
        mot, expert = self.model.mot, self.model.action_expert
        observer = self.observer
        from fastwam.models.wan22.mot import flash_attention, modulate

        def step(latents_action,timestep_action,context,context_mask,
                 video_cache_k,video_cache_v,action_attention_mask,cache):
            x, _t, t_mod, ctx, ctx_mask, freqs = expert.prepare(
                action_tokens=latents_action,timestep=timestep_action,
                context=context,context_mask=context_mask)
            updated = []
            for layer in range(30):
                block = expert.blocks[layer]
                b = 3*layer
                # Do not run QKV projections when the joint-attention block is skipped.
                if row[b]:
                    branch = cache[b]
                    if not row[b+2]:
                        _,_,_,shift,scale,mlp_gate = mot._split_modulation(block,t_mod)
                else:
                    q,k,v,_,gate,shift,scale,mlp_gate,_ = mot._build_expert_attention_io(
                        expert=expert,block=block,x=x,freqs=freqs,t_mod=t_mod)
                    mixed = flash_attention(q=q,k=torch.cat([video_cache_k[layer],k],dim=1),
                        v=torch.cat([video_cache_v[layer],v],dim=1),num_heads=mot.num_heads,
                        ctx_mask=action_attention_mask.to(device=q.device))
                    branch = gate*block.self_attn.o(mixed)
                x = x+branch
                updated.append(branch)
                if observer is not None: observer(self.current_step,b,branch,row[b])
                if row[b+1]:
                    branch = cache[b+1]
                else:
                    branch = block.cross_attn(block.norm3(x),ctx,ctx_mask=ctx_mask.unsqueeze(1))
                x = x+branch
                updated.append(branch)
                if observer is not None: observer(self.current_step,b+1,branch,row[b+1])
                if row[b+2]:
                    branch = cache[b+2]
                else:
                    branch = mlp_gate*block.ffn(modulate(block.norm2(x),shift,scale))
                x = x+branch
                updated.append(branch)
                if observer is not None: observer(self.current_step,b+2,branch,row[b+2])
            return expert.post(x),updated
        return step

    def __call__(self,latents,context,context_mask,vk,vv,mask,ts,ds):
        cache = [None]*90
        for tindex,(t,delta) in enumerate(zip(ts,ds)):
            if self.observer is not None: self.current_step = tindex
            pred,cache = self.steps[self.mask[tindex]](latents_action=latents,
                timestep_action=t.unsqueeze(0).to(dtype=latents.dtype,device=self.model.device),
                context=context,context_mask=context_mask,video_cache_k=vk,
                video_cache_v=vv,action_attention_mask=mask,cache=cache)
            latents = self.model.infer_action_scheduler.step(pred,delta,latents)
        return latents


class Collector:
    def __init__(self): self.entries = {}

    def __call__(self,t,b,branch,skip):
        assert not skip and (t,b) not in self.entries
        self.entries[t,b] = branch.detach().clone()

    def statistics(self):
        assert len(self.entries) == 900
        cosine, l1 = [], []
        for b in range(90):
            x = torch.stack([self.entries[t,b] for t in range(10)]).float().flatten(1)
            unit = torch.nn.functional.normalize(x,dim=1,eps=1e-8)
            cosine.append((unit@unit.T).cpu().numpy())
            # Eq13 full ordered-pair average; scaling differs from official
            # unordered mean by constant 0.9 for N=10, leaving top-k unchanged.
            l1.append(float(torch.cdist(x.unsqueeze(0),x.unsqueeze(0),p=1).mean()/x.shape[1]))
        return np.stack(cosine),np.array(l1)
