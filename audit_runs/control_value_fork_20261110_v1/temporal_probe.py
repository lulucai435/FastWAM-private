"""Matched-query world intervention and graph-independent per-episode history."""
import torch
import torch.nn.functional as F


class History:
    def __init__(self):self.reset()
    def reset(self):
        self.key=self.k=self.v=self.residual=self.mask=None
        self.plan_index=None
    def reason(self,key,k,v,mask):
        if self.k is None:return 'first_plan'
        if key!=self.key:return 'instruction_or_episode_changed'
        def signature(x):return (x.shape,x.dtype,x.device)
        if any(signature(a)!=signature(b) for a,b in ((k,self.k),(v,self.v),(mask,self.mask))):return 'shape_or_dtype_changed'
        if not torch.equal(mask,self.mask):return 'visibility_changed'
        return ''
    def commit(self,key,k,v,residual,mask,plan_index):
        # copy_ into owned allocations: never retain a view of graph-owned output.
        for name,value in (('k',k),('v',v),('residual',residual),('mask',mask)):
            old=getattr(self,name)
            if old is None or old.shape!=value.shape or old.dtype!=value.dtype or old.device!=value.device:
                setattr(self,name,value.detach().clone().contiguous())
            else:old.copy_(value)
        self.key=key;self.plan_index=plan_index


def projected_change(current,previous,gate,residual,weight):
    difference=F.linear(current.float()-previous.float(),weight,bias=None)*gate.float()
    return torch.stack((difference.square().mean().sqrt(),residual.float().square().mean().sqrt()))


def temporal_readout(q,ka,va,kw,vw,old_kw,old_vw,mask,gate,residual,old_residual,weight,num_heads):
    from fastwam.models.wan22.mot import flash_attention
    # Both interventions use eight queries and identical layouts/backends. Do
    # not compare a native32-query output with a separately computed8-query output.
    def read(k,v):
        return flash_attention(q=q.contiguous(),k=torch.cat((k,ka),1).contiguous(),
            v=torch.cat((v,va),1).contiguous(),num_heads=num_heads,ctx_mask=mask.contiguous())
    now=read(kw,vw);before=read(old_kw,old_vw)
    interaction=projected_change(now,before,gate,residual,weight)
    visibility=mask[...,:vw.shape[1]]
    visibility=visibility if visibility.dtype==torch.bool else torch.isfinite(visibility)
    visibility=visibility.reshape(-1,visibility.shape[-1]).any(0)
    count=visibility.sum().float()*vw.shape[0]*vw.shape[-1]
    def visible_rms(value):
        return (torch.where(visibility[None,:,None],value.float().square(),0.).sum()/count).sqrt()
    world=torch.stack((visible_rms(vw-old_vw),visible_rms(vw)))
    drift=torch.stack(((residual.float()-old_residual.float()).square().mean().sqrt(),
                       residual.float().square().mean().sqrt()))
    return torch.cat((interaction,world,drift))


class TemporalProbe:
    def __init__(self,model,compiled=True):
        self.weight=model.action_expert.blocks[2].self_attn.o.weight.detach().float().clone()
        self.heads=model.mot.num_heads
        def run(q,ka,va,kw,vw,old_kw,old_vw,mask,gate,r,old_r):
            return temporal_readout(q,ka,va,kw,vw,old_kw,old_vw,mask,gate,r,old_r,self.weight,self.heads)
        self.plain=torch.compile(run,fullgraph=True,dynamic=False,options={'triton.cudagraphs':False}) if compiled else run
        if compiled:
            from legacy_runtime import GraphLoop
            self.run=GraphLoop(self.plain)
        else:self.run=self.plain
    @staticmethod
    def current(state,args):
        cap=state[7]
        q,ka,va=cap[4:7];gate,residual=cap[8:10]
        mask=args[5][...,:8,:]
        return q,ka,va,args[3][2],args[4][2],mask,gate,residual
    def __call__(self,state,args,history):
        q,ka,va,kw,vw,mask,gate,residual=self.current(state,args)
        return self.run(q,ka,va,kw,vw,history.k,history.v,mask,gate,residual,history.residual)
