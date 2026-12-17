"""Causal per-plan routing: one prefix, a frozen decision, one suffix."""
import hashlib
import time
from contextlib import contextmanager
import numpy as np
import torch
from validation_runtime import ValidationSegments
from legacy_runtime import GraphLoop
from fit import predict
from run_common import masks, fit_bundle


@contextmanager
def count_fresh(model):
    original=model.mot._build_expert_attention_io
    layers={id(b):i for i,b in enumerate(model.action_expert.blocks)}
    seen=[]
    def wrapped(*args,**kwargs):
        seen.append(layers[id(kwargs['block'])]);return original(*args,**kwargs)
    model.mot._build_expert_attention_io=wrapped
    try:yield seen
    finally:model.mot._build_expert_attention_io=original


def input_features(state,args,proprio,probe,control,include_interaction):
    visibility=args[5][...,:8,:args[4][2].shape[1]]
    visibility=visibility if visibility.dtype==torch.bool else torch.isfinite(visibility)
    visibility=visibility.reshape(-1,visibility.shape[-1]).any(0)
    h,motion,residual,world=control(state[8],args[4][2],visibility)
    interaction=probe(state[7])[:2] if include_interaction else torch.zeros_like(residual)
    # One transfer for all small readouts; input proprio is available pre-suffix.
    packed=torch.cat((h,motion,residual,world,interaction)).float().cpu().numpy().copy()
    result=dict(input=np.asarray(proprio,dtype=np.float64).reshape(1,14),prefix=packed[:19][None],
        motion=packed[19:27][None],residual_raw=packed[27:29][None],world_raw=packed[29:31][None],
        interaction_raw=packed[31:33][None])
    assert all(np.isfinite(v).all() for v in result.values())
    return result


class Router:
    def __init__(self,model,method):
        self.model,self.method=model,method
        self.bank=masks();self.fit=fit_bundle()
        self.segments=ValidationSegments(model,compiled=True)
        self.prefix=GraphLoop(self.segments.main_prefix)
        self.probe=GraphLoop(self.segments.probe_features)
        self.control=GraphLoop(self.segments.control_features)
        self.suffix_fn={b:self.segments.suffix(a['mask']) for b,a in self.bank.items()}
        self.suffix={b:GraphLoop(fn) for b,fn in self.suffix_fn.items()}
        self.warming=False;self.last=None;self.proprio=None;self.gate=None
        self.rng=None
        self.feature_start=torch.cuda.Event(enable_timing=True)
        self.feature_end=torch.cuda.Event(enable_timing=True)

    def reset_episode(self,task,index,scene_seed):
        digest=hashlib.sha256(f'budget_random_v1:{task}:{index}:{scene_seed}'.encode()).digest()
        self.rng=np.random.default_rng(int.from_bytes(digest[:8],'little'))

    def warm(self,args,state):
        eager=ValidationSegments(self.model,compiled=False)
        with count_fresh(self.model) as prefix_calls:
            eager_state=eager.main_prefix(*args)
        assert prefix_calls==list(range(30))+[0,1,2]
        numerical={};counts={}
        for budget in (97,165):
            with count_fresh(self.model) as suffix_calls:
                eager_action=eager.suffix(self.bank[budget]['mask'])(eager_state[:7],*args[1:]).clone()
            expected=[i for row in self.bank[budget]['mask'] for i,skip in enumerate(row) if not skip]
            assert prefix_calls+suffix_calls==expected
            counts[str(budget)]=len(prefix_calls)+len(suffix_calls)
            action=self.suffix[budget](state[:7],*args[1:]).clone()
            delta=action.float()-eager_action.float()
            metric={'max_abs':float(delta.abs().max()),'rmse32':float(delta.square().mean().sqrt())}
            assert metric['max_abs']<=.25 and metric['rmse32']<=.02,metric
            assert torch.equal(action,self.suffix_fn[budget](state[:7],*args[1:]))
            assert torch.equal(action,self.suffix[budget](state[:7],*args[1:]))
            numerical[str(budget)]=metric
        # Readouts may not mutate either continuation or its source prefix.
        before={b:self.suffix[b](state[:7],*args[1:]).clone() for b in (97,165)}
        features=input_features(state,args,self.proprio,self.probe,self.control,True)
        for b in (97,165):assert torch.equal(before[b],self.suffix[b](state[:7],*args[1:]))
        self.gate=dict(passed=True,actual_prefix_calls=len(prefix_calls),actual_total_calls=counts,
            backend_metrics=numerical,compiled_repeat_exact=True,readout_does_not_change_actions=True,
            prefix_runs_once_during_scored_plan=True)
        return before[97]

    def freeze(self):
        for graph in (self.prefix,self.probe,self.control,*self.suffix.values()):graph.allow_capture=False

    def __call__(self,*args):
        state=self.prefix(*args)
        if self.warming:return self.warm(args,state)
        score=None;threshold=None;feature_ms=cpu_ms=0.;features=None;random_draw=None
        if self.method in ('fixed97','fixed165'):
            budget=int(self.method[5:])
        elif self.method=='random':
            calibration=self.fit['methods']['plus_interaction']['calibration']
            probability=calibration['calibrated_high_count']/calibration['calibration_rows']
            random_draw=float(self.rng.random())
            budget=165 if random_draw<probability else 97
        else:
            name={'world_action':'plus_interaction','baseline':'baseline','motion':'motion_only'}[self.method]
            self.feature_start.record()
            # End event is recorded inside a wrapping control/probe below, before CPU transfer.
            def control(*values):
                result=self.control(*values)
                if self.method!='world_action':self.feature_end.record()
                return result
            def probe(*values):
                result=self.probe(*values);self.feature_end.record();return result
            features=input_features(state,args,self.proprio,probe,control,self.method=='world_action')
            feature_ms=float(self.feature_start.elapsed_time(self.feature_end))
            started=time.perf_counter()
            fitted=self.fit['methods'][name]
            score=float(predict(fitted['model'],features,np.array([0]))[0])
            threshold=float(fitted['calibration']['threshold'])
            budget=165 if score>threshold else 97
            cpu_ms=(time.perf_counter()-started)*1000
        self.last=dict(budget=budget,layer_calls=budget,prefix_calls=33,suffix_calls=budget-33,
            mask_sha256=self.bank[budget]['mask_sha256'],predicted_gain=score,threshold=threshold,
            feature_gpu_ms=feature_ms,selector_cpu_ms=cpu_ms,random_draw=random_draw,
            selector_features={k:v.reshape(-1).tolist() for k,v in features.items()} if features is not None else None)
        return self.suffix[budget](state[:7],*args[1:])
