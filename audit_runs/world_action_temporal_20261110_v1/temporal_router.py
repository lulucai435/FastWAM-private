"""One shared prefix, causal temporal readout, then exactly one deployed suffix."""
import hashlib
import time
from contextlib import contextmanager
import numpy as np
import torch
from common import masks,bundle
from learning import predict
from validation_runtime import ValidationSegments
from legacy_runtime import GraphLoop
from temporal_probe import History,TemporalProbe

@contextmanager
def count_fresh(model):
    original=model.mot._build_expert_attention_io
    layers={id(b):i for i,b in enumerate(model.action_expert.blocks)};seen=[]
    def wrapped(*args,**kwargs):
        seen.append(layers[id(kwargs['block'])]);return original(*args,**kwargs)
    model.mot._build_expert_attention_io=wrapped
    try:yield seen
    finally:model.mot._build_expert_attention_io=original

def change_controls(v,old_v,r,old_r,visibility):
    count=visibility.sum().float()*v.shape[0]*v.shape[-1]
    def rms(x):return (torch.where(visibility[None,:,None],x.float().square(),0.).sum()/count).sqrt()
    return torch.stack((rms(v-old_v),rms(v),(r.float()-old_r.float()).square().mean().sqrt(),r.float().square().mean().sqrt()))

class Router:
    def __init__(self,model,method):
        self.model,self.method=model,method;self.bank=masks()
        self.fit=None if method=='teacher' else bundle()
        self.segments=ValidationSegments(model,compiled=True)
        self.prefix=GraphLoop(self.segments.main_prefix)
        self.control=GraphLoop(self.segments.control_features)
        self.changes=GraphLoop(torch.compile(change_controls,fullgraph=True,dynamic=False,options={'triton.cudagraphs':False}))
        self.probe=TemporalProbe(model)
        budgets=(97,165,300) if method=='teacher' else (97,138,165)
        self.suffix_fn={b:self.segments.suffix(self.bank[b]['mask']) for b in budgets}
        self.suffix={b:GraphLoop(fn) for b,fn in self.suffix_fn.items()}
        self.history=History();self.warming=False;self.proprio=None;self.prompt=None
        self.on_features=None;self.on_labels=None;self.last=None;self.gate=None
        self.force_budget=None;self.disable_selector=False

    def reset_episode(self,task,index,seed):
        self.history.reset();self.plan_index=0;self.episode=(task,index,seed)
        digest=hashlib.sha256(f'temporal_random_v1:{task}:{index}:{seed}'.encode()).digest()
        self.rng=np.random.default_rng(int.from_bytes(digest[:8],'little'))

    def features(self,state,args,history,kind):
        q,ka,va,kw,vw,mask,gate,r=self.probe.current(state,args)
        visible=mask[...,:vw.shape[1]]
        visible=visible if visible.dtype==torch.bool else torch.isfinite(visible)
        visible=visible.reshape(-1,visible.shape[-1]).any(0)
        h,motion,_,_=self.control(state[8],vw,visible)
        raw=torch.zeros(6,device=h.device,dtype=h.dtype)
        if history.k is not None:
            if kind in ('temporal','teacher'):raw=self.probe(state,args,history)
            elif kind in ('world','residual'):
                changes=self.changes(vw,history.v,r,history.residual,visible)
                raw=torch.cat((changes.new_zeros(2),changes))
        packed=torch.cat((h,motion,raw)).float().cpu().numpy().copy()
        result=dict(input=np.asarray(self.proprio,float).reshape(-1).tolist(),prefix=packed[:19].tolist(),
            motion=packed[19:27].tolist(),temporal_raw=packed[27:29].tolist(),
            world_raw=packed[29:31].tolist(),residual_raw=packed[31:33].tolist())
        assert all(np.isfinite(v).all() for v in result.values()),'Nonfinite feature'
        return result

    def warm(self,args,state):
        eager=ValidationSegments(self.model,compiled=False)
        with count_fresh(self.model) as pc:es=eager.main_prefix(*args)
        assert pc==list(range(30))+[0,1,2]
        metrics={};counts={};before={}
        for b in self.suffix:
            with count_fresh(self.model) as sc:ea=eager.suffix(self.bank[b]['mask'])(es[:7],*args[1:]).clone()
            expected=[i for row in self.bank[b]['mask'] for i,skip in enumerate(row) if not skip]
            assert pc+sc==expected
            action=self.suffix[b](state[:7],*args[1:]).clone();d=action.float()-ea.float()
            m=dict(max_abs=float(d.abs().max()),rmse32=float(d.square().mean().sqrt()))
            assert m['max_abs']<=.25 and m['rmse32']<=.02,m
            assert torch.equal(action,self.suffix_fn[b](state[:7],*args[1:]))
            assert torch.equal(action,self.suffix[b](state[:7],*args[1:]))
            metrics[str(b)]=m;counts[str(b)]=len(pc)+len(sc);before[b]=action
        local=History();q,ka,va,k,v,mask,gate,r=self.probe.current(state,args)
        local.commit('warm',k,v,r,mask,0)
        f=self.features(state,args,local,'teacher')
        assert f['temporal_raw'][0]==0. and f['world_raw'][0]==0. and f['residual_raw'][0]==0.,f
        self.features(state,args,local,'world')
        for b in before:assert torch.equal(before[b],self.suffix[b](state[:7],*args[1:]))
        self.gate=dict(passed=True,actual_prefix_calls=33,actual_total_calls=counts,backend_metrics=metrics,
            compiled_repeat_exact=True,readout_does_not_change_actions=True,identical_world_zero=True,
            warmup_does_not_commit_history=True)
        return before[97]

    def freeze(self):
        for graph in (self.prefix,self.control,self.changes,self.probe.run,*self.suffix.values()):graph.allow_capture=False

    def __call__(self,*args):
        state=self.prefix(*args)
        if self.warming:return self.warm(args,state)
        key=(*self.episode,str(self.prompt))
        q,ka,va,k,v,mask,gate,r=self.probe.current(state,args)
        fixed=self.method.startswith('fixed') or self.disable_selector
        reason=self.history.reason(key,k,v,mask) if not fixed else 'fixed_policy'
        valid=not reason;features=None;score=threshold=draw=None;readout_ms=0.
        if reason and not fixed:self.history.reset()
        kind=self.fit['simple_kind'] if self.method=='simple' else self.method
        if self.method=='teacher' or (valid and kind not in ('random',) and not fixed):
            started=time.perf_counter();features=self.features(state,args,self.history,kind)
            readout_ms=(time.perf_counter()-started)*1000
        started=time.perf_counter()
        if fixed:budget=int(self.method[5:]) if self.method.startswith('fixed') else 97
        elif self.method=='teacher' or not valid:budget=165
        elif kind=='random':
            draw=float(self.rng.random());budget=165 if draw<self.fit['models']['temporal']['calibration']['valid_high_probability'] else 97
        else:
            fitted=self.fit['models'][kind]
            score=float(predict(fitted['model'],[dict(features=features)])[0]);threshold=fitted['calibration']['threshold']
            budget=165 if score>threshold else 97
        decision_ms=(time.perf_counter()-started)*1000
        if self.force_budget is not None:budget=self.force_budget
        shadow=0
        if self.method=='teacher':
            assert self.on_features and self.on_labels
            # Persist available inputs/features before running ANY candidate suffix.
            self.on_features(self.plan_index,features,valid,reason,args[0])
            if valid:
                outputs={b:self.suffix[b](state[:7],*args[1:]).clone() for b in (97,165,300)}
                errors=[float((outputs[b][:,:8].float()-outputs[300][:,:8].float()).square().mean().sqrt()) for b in (97,165)]
                action=outputs[165];shadow=(97-33)+(300-33)
            else:action=self.suffix[165](state[:7],*args[1:]);errors=None
            self.on_labels(self.plan_index,errors,shadow)
        else:action=self.suffix[budget](state[:7],*args[1:])
        started=time.perf_counter()
        if not fixed:self.history.commit(key,k,v,r,mask,self.plan_index)
        self.last=dict(budget=budget,layer_calls=budget,prefix_calls=33,suffix_calls=budget-33,
            mask_sha256=self.bank[budget]['mask_sha256'],history_valid=valid,fallback_reason=reason,
            predicted_gain=score,threshold=threshold,random_draw=draw,feature_wall_ms=readout_ms,
            selector_cpu_ms=decision_ms,history_enqueue_ms=(time.perf_counter()-started)*1000,
            selector_features=features,shadow_extra_layer_calls=shadow,total_collection_layer_calls=budget+shadow)
        self.plan_index+=1
        return action
