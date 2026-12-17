"""Closed-loop lifecycle/telemetry around the unchanged validated selector."""
from __future__ import annotations
import functools
import hashlib
import json
import os
import time
from pathlib import Path
import torch
from fastwam.models.wan22.ab_select import HeadKVSelector, load_prototypes

ROOT = Path(__file__).resolve().parent.parent
SPEC = {
    'libero': (98, 7, (49,25), '5e02236f94ded45d3cba100c2d9ef1f943bcaf8ec3f34e60c49b17fd6afa1033'),
    'robotwin': (120, 14, (60,30), '1c29dd70bcb5c5d661267f9723ab26af52ea97d3dc4f0fa731976d4cf3e29f2e'),
}

def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def tensor_hash(x):
    if isinstance(x,(list,tuple)):
        return hashlib.sha256(''.join(tensor_hash(v) for v in x).encode()).hexdigest()
    x=torch.as_tensor(x).detach().cpu().contiguous()
    return hashlib.sha256(str((str(x.dtype),tuple(x.shape))).encode()+x.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()

def atomic_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(value,indent=2,allow_nan=False)+'\n'
    if path.exists():
        if json.loads(path.read_text()) != value: raise RuntimeError(f'Immutable artifact conflict: {path}')
        return
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('w') as f: f.write(text); f.flush(); os.fsync(f.fileno())
    # Link atomically without replacing a concurrent writer's output.
    try: os.link(temp,path)
    except FileExistsError:
        if json.loads(path.read_text()) != value: raise RuntimeError(f'Concurrent artifact conflict: {path}')
    finally: temp.unlink(missing_ok=True)

class LifecycleSelector(HeadKVSelector):
    def __post_init__(self):
        super().__post_init__()
        self.prepare_calls=0; self.calls=[0]*30; self.shapes={}
        self.expected_video=None; self.selection_ms=0.

    def prepare(self,video_k,video_v):
        self.prepare_calls+=1
        assert self.prepare_calls==1 and len(video_k)==len(video_v)==30
        for k,v in zip(video_k,video_v):
            assert k.shape==v.shape==(1,self.expected_video,3072)
        torch.cuda.synchronize(); t=time.perf_counter()
        result=super().prepare(video_k,video_v)
        torch.cuda.synchronize(); self.selection_ms=1000*(time.perf_counter()-t)
        for idx in result:
            assert idx.shape==(1,24,self.keep)
            assert torch.equal(idx,idx[:,:1].expand_as(idx))
            assert (idx>=0).all() and (idx<self.expected_video).all() and (idx.diff(dim=-1)>0).all()
        self.initial_hash=tensor_hash(result)
        self.identity_versions=[(id(x),x.data_ptr()) for x in result]
        return result

    def attend(self,layer_idx,q_action,k_action,v_action,k_video,v_video,attention_mask=None):
        assert self.prepare_calls==1
        idx=self.indices[layer_idx]
        assert (id(idx),idx.data_ptr())==self.identity_versions[layer_idx]
        assert q_action.shape==k_action.shape==v_action.shape==(1,32,3072)
        assert k_video.shape==v_video.shape==(1,self.expected_video,3072)
        assert attention_mask is not None and attention_mask.dtype==torch.bool
        assert attention_mask.shape==(32,self.expected_video+32)
        self.calls[layer_idx]+=1; assert self.calls[layer_idx]<=10
        self.shapes[str(layer_idx)]={'action_qkv':[1,32,3072],'video_kv':[1,self.expected_video,3072], 'heads':24,'head_dim':128,'mask':list(attention_mask.shape),'keep':self.keep}
        return super().attend(layer_idx,q_action,k_action,v_action,k_video,v_video,attention_mask)

    def finish(self):
        assert self.calls==[10]*30 and self.prepare_calls==1
        assert tensor_hash(self.indices)==self.initial_hash

class RolloutRuntime:
    def __init__(self,model,cfg,benchmark):
        self.model=model; self.cfg=cfg; self.benchmark=benchmark
        self.video,self.action_dim,self.budgets,expected=SPEC[benchmark]
        self.mode=str(cfg.get('ab_mode','full')); self.keep=cfg.get('ab_keep')
        assert self.mode in ('full','B_shared')
        assert not bool(cfg.get('compile_action_infer',False))
        assert (model.mot.num_layers,model.mot.num_heads,model.mot.attn_head_dim)==(30,24,128)
        self.prototypes=None
        path=cfg.get('ab_prototype_path')
        if not path: raise ValueError('Explicit benchmark prototype path required, including Full provenance')
        self.prototype_sha=file_hash(path); assert self.prototype_sha==expected
        bank,meta=load_prototypes(path)
        assert bank.shape==(30,24,4,128) and torch.isfinite(bank).all()
        assert meta['query_space']=='post_norm_post_rope' and all(n>0 for n in meta['seen_per_layer'])
        if self.mode=='B_shared':
            assert self.keep in self.budgets
            self.prototypes=bank
        else: assert self.keep is None
        self.method='Full' if self.mode=='full' else ('B_shared_50' if self.keep==self.budgets[0] else 'B_shared_25')
        self.total_plans=0; self.episode_plans=[]; self.trace_path=None
        model.mot._ab_selector=None; model.mot._ab_query_collector=None
        self.original_infer=model.infer_action
        @functools.wraps(self.original_infer)
        def wrapped(*args,**kwargs): return self.infer(*args,**kwargs)
        model.infer_action=wrapped
        self.original_denoise=model._denoise_action_with_video_cache
        @functools.wraps(self.original_denoise)
        def denoise(*args,**kwargs):
            start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
            start.record(); result=self.original_denoise(*args,**kwargs); end.record()
            self.action_events.append((start,end)); return result
        model._denoise_action_with_video_cache=denoise
        model._closed_loop=self

    def begin_episode(self,trace_path=None):
        assert self.model.mot._ab_selector is None and self.model.mot._ab_query_collector is None
        self.episode_plans=[]; self.trace_path=Path(trace_path) if trace_path else None

    def infer(self,*args,**kwargs):
        assert kwargs.get('compile_action_infer',False) is False
        assert kwargs.get('action_horizon')==32 and kwargs.get('num_inference_steps')==10
        assert self.model.mot._ab_selector is None and self.model.mot._ab_query_collector is None
        selector=None
        if self.mode=='B_shared':
            selector=LifecycleSelector(mode=self.mode,keep=self.keep,num_heads=24,prototypes=self.prototypes)
            selector.expected_video=self.video
        self.action_events=[]
        torch.cuda.synchronize(); started=time.perf_counter()
        self.model.mot._ab_selector=selector
        try:
            result=self.original_infer(*args,**kwargs)
            torch.cuda.synchronize(); elapsed=1000*(time.perf_counter()-started)
            assert result['action'].shape==(32,self.action_dim) and torch.isfinite(result['action']).all()
            assert len(self.action_events)==10, 'Action-DiT eager route/NFE mismatch'
            if selector: selector.finish()
            row={'plan':len(self.episode_plans),'global_plan':self.total_plans,'method':self.method,
                 'inference_ms':elapsed,'action_dit_ms':sum(a.elapsed_time(b) for a,b in self.action_events),
                 'selector_ms':selector.selection_ms if selector else 0.,
                 'mask_hash':selector.initial_hash if selector else 'full',
                 'selector_prepare_calls':selector.prepare_calls if selector else 0,
                 'layer_calls':selector.calls if selector else [10]*30}
            self.episode_plans.append(row); self.total_plans+=1
            if self.trace_path:
                self.trace_path.parent.mkdir(parents=True,exist_ok=True)
                with self.trace_path.open('a') as f: f.write(json.dumps(row)+'\n'); f.flush()
                if selector:
                    shape_file=self.trace_path.parent/f'shapes_{self.method}.json'
                    atomic_json(shape_file,selector.shapes)
            return result
        finally:
            self.model.mot._ab_selector=None; self.model.mot._ab_query_collector=None
