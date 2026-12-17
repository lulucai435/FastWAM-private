"""Whole-layer interventions and sequential, fixed-count diagnostic policies."""
import torch
from features import LAYERS,STEPS,query,available,prepare_world


class ValueLoop:
    def __init__(self,model,collect=False,intervention=None,policy=None):
        self.model,self.collect,self.intervention,self.policy=model,collect,intervention,policy
        self.trace={};self.decisions=[]

    @torch.inference_mode()
    def __call__(self,latents,context,context_mask,vk,vv,mask,ts,ds):
        from fastwam.models.wan22.mot import flash_attention
        self.trace={};self.decisions=[]
        cache={};history={};latents=latents.clone()
        expert,mot=self.model.action_expert,self.model.mot
        world=prepare_world(vk,vv,mask) if self.policy is not None else None
        for t,(time,delta) in enumerate(zip(ts,ds)):
            timestep=time.unsqueeze(0).to(latents)
            x,_,tm,ctx,cm,freqs=expert.prepare(action_tokens=latents,timestep=timestep,
                                             context=context,context_mask=context_mask)
            remaining=6;needed=3
            for l,block in enumerate(expert.blocks):
                before=x
                skip=False;old=None
                if self.intervention is not None:
                    target_l,target_t,anchor=self.intervention
                    if (l,t)==(target_l,target_t) and anchor<t:
                        skip=True;old=history[anchor,l][2]
                if self.policy is not None and l in LAYERS and t in STEPS:
                    ot,ox,oq,ores=cache[l]
                    assert t-ot==1, 'Restricted diagnostic policy must use age one'
                    cq=query(self.model,l,x,freqs,tm)
                    f=available(self.model,l,t,t-ot,x,ox,cq,oq,ores,world[l])
                    score=float(self.policy.score(*f))
                    skip=needed>0 and (needed==remaining or score<=self.policy.threshold[t])
                    self.decisions.append(dict(step=t,layer=l,score=score,skip=skip,
                                                forced=needed==remaining and needed>0))
                    needed-=int(skip);remaining-=1;old=ores
                if skip:
                    x=x+old
                    continue
                q,k,v,residual,gate,shift,scale,mgate,_=mot._build_expert_attention_io(
                    expert=expert,block=block,x=x,freqs=freqs,t_mod=tm)
                attn=flash_attention(q=q,k=torch.cat((vk[l],k),1),v=torch.cat((vv[l],v),1),
                                     num_heads=mot.num_heads,ctx_mask=mask)
                x=mot._apply_expert_post_block_tensor(block=block,residual_x=residual,
                    mixed_attn_out=attn,gate_msa=gate,shift_mlp=shift,scale_mlp=scale,
                    gate_mlp=mgate,context=ctx,context_mask=cm)
                res=x-before
                if self.intervention is not None and (l,t,t)==self.intervention:
                    # Age-zero control measures BF16 subtract/add reconstruction error.
                    x=before+res
                if l in LAYERS:
                    if self.collect:
                        assert torch.equal(q,query(self.model,l,before,freqs,tm)), 'Pre-decision query differs from native'
                        self.trace[t,l]=dict(x=before.clone(),q=q.clone(),res=res.clone())
                    if self.policy is not None:cache[l]=(t,before.clone(),q.clone(),res.clone())
                    if self.intervention is not None and l==self.intervention[0]:
                        history[t,l]=(before,q,res.clone())
            if self.policy is not None and t in STEPS:
                assert needed==0 and remaining==0
            latents=self.model.infer_action_scheduler.step(expert.post(x),delta,latents)
        if self.policy is not None:assert sum(x['skip'] for x in self.decisions)==9
        return latents
