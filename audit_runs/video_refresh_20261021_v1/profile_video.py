import argparse
import functools
from pathlib import Path
import random
import time
import numpy as np
import torch
from experiment import verify,read,dump,states,seal,checked,global_loop,errors,csv_write
from model_io import load_model,inputs,counters
from legacy_runtime import adapt_infer
from video_policy import PrefillGraph,PromptCache


class Instrument:
    def __init__(self):self.undo=[];self.events=[]
    def wrap(self,obj,attr,label):
        old=getattr(obj,attr)
        @functools.wraps(old)
        def fn(*args,**kw):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record();value=old(*args,**kw);b.record()
            self.events.append((label,a,b));return value
        setattr(obj,attr,fn);self.undo.append((obj,attr,old))
    def clear(self):self.events=[]
    def restore(self):
        for obj,attr,old in reversed(self.undo):setattr(obj,attr,old)
    def values(self):
        out={}
        for name,a,b in self.events:out[name]=out.get(name,0.)+a.elapsed_time(b)
        return out


@torch.inference_mode()
def run(attempt,method):
    verify();out=attempt/method;out.mkdir(parents=True,exist_ok=False)
    model,meta=load_model(out);selected=states('test');kwargs=[inputs(s) for s in selected]
    # Establish exact native-Global50 eager-video output on these current inputs.
    graph=global_loop(model);infer=adapt_infer(model,graph)
    native=[]
    for kw in kwargs:native.append(infer(**kw)['action'].clone())
    vg=None;text=None
    if method!='global50':
        vg=PrefillGraph(model.mot.prefill_video_cache_tensor)
        model.mot.prefill_video_cache_tensor=vg
    if method=='video_cg_textcache':
        text=PromptCache(model.encode_prompt);model.encode_prompt=text
    outputs={};checks=[]
    for i,(s,kw) in enumerate(zip(selected,kwargs)):
        for _ in range(3):action=infer(**kw)['action']
        d=errors(action,native[i]);assert d['rmse32']<=.02 and d['max_abs']<=.25,d
        checks.append(dict(state_id=s['id'],check='vs_eager_video_global50',**d));outputs[str(s['id'])]=action.numpy().copy()
        print('PROFILE_WARMUP',method,s['id'],flush=True)
    graph.allow_capture=False
    if vg:vg.graph.allow_capture=False
    # For graph input freshness, compare changed image/proprio against dense video.
    if vg:
        from experiment import BASE
        # Obtain bound native method from the class, bypassing instance replacement.
        dense=type(model.mot).prefill_video_cache_tensor.__get__(model.mot,type(model.mot))
        changed=dict(kwargs[0],input_image=kwargs[-1]['input_image'],proprio=kwargs[-1]['proprio'],initial_noise=-kwargs[0]['initial_noise'])
        actual=infer(**changed)['action']
        model.mot.prefill_video_cache_tensor=dense;expected=infer(**changed)['action']
        model.mot.prefill_video_cache_tensor=vg
        d=errors(actual,expected);assert d['rmse32']<=.02 and d['max_abs']<=.25,d
        checks.append(dict(state_id=-1,check='changed_live_inputs',**d))
    before=counters();rows=[];rng=random.Random(20261021)
    for rep in range(5):
        order=list(range(len(selected)));rng.shuffle(order)
        for i in order:
            torch.cuda.synchronize();start=time.perf_counter();action=infer(**kwargs[i])['action']
            torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
            assert torch.equal(action,torch.from_numpy(outputs[str(selected[i]['id'])]))
            rows.append(dict(state_id=selected[i]['id'],repeat=rep,wall_ms=elapsed))
    assert before==counters()
    # Coarse instrumentation is a separate pass; never sum with normal wall times.
    inst=Instrument()
    for obj,attr,label in [(model,'_encode_input_image_latents_tensor','image_vae_ms'),
            (model,'encode_prompt','text_ms'),(model,'_append_proprio_to_context','proprio_ms'),
            (model.video_expert,'prepare','video_prepare_ms'),
            (model.mot,'prefill_video_cache_tensor','video_prefill_ms'),
            (model,'_audit_runner','action_global50_ms')]:inst.wrap(obj,attr,label)
    coarse=[]
    for rep in range(2):
        for s,kw in zip(selected,kwargs):
            inst.clear();torch.cuda.synchronize();start=time.perf_counter();action=infer(**kw)['action']
            torch.cuda.synchronize();wall=(time.perf_counter()-start)*1000
            assert torch.equal(action,torch.from_numpy(outputs[str(s['id'])]))
            values=inst.values()
            coarse.append(dict(state_id=s['id'],repeat=rep,instrumented_wall_ms=wall,
                unassigned_wall_ms=wall-sum(values.values()),**values))
    inst.restore();assert before==counters();assert not counters().get('graph_break',{})
    meta.update(method=method,action_graph_captures=graph.capture_count,
        video_graph_captures=vg.graph.capture_count if vg else 0,
        text_encoder_calls_after_cache=text.calls if text else None,
        normal_wall_scope='Model infer_action to CPU action return, input setup excluded',
        coarse_scope='Separate CUDA event spans include launch gaps; unassigned wall is not CPU-only time',
        cache_scope='Text-only cache valid within fixed checkpoint/encoder/prompt; live proprio appended every call',
        compiler_before=before,compiler_after=counters())
    dump(out/'runtime_config.json',meta);dump(out/'numerical_checks.json',checks)
    np.savez(out/'actions.npz',**outputs);csv_write(out/'wall.csv',rows);csv_write(out/'coarse.csv',coarse)
    seal(out,['CONFIG.yaml','runtime_config.json','numerical_checks.json','actions.npz','wall.csv','coarse.csv'],wall_samples=len(rows),coarse_samples=len(coarse))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--attempt',type=Path,required=True)
    p.add_argument('--method',choices=['global50','video_cg','video_cg_textcache'],required=True)
    a=p.parse_args();run(a.attempt,a.method)
