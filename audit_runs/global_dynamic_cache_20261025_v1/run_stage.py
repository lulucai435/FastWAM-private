"""GPU stages with durable receipts; exactly one fixed-budget family per process."""
import argparse
import time
import traceback
import numpy as np
import torch
from common import ROOT,BUDGETS,TOLERANCES,read,dump,sha,checked,seal,verify
from model_io import load_model,inputs,counters
from runtime import ActionLoop,GraphLoop,adapt_infer
from video_policy import PrefillGraph,PromptCache
from online_runtime import OnlineRouter
from risk_selector import Selector


def setup(out):
    model,meta=load_model(out)
    import torch._dynamo.config as dc
    dc.cache_size_limit=256;dc.accumulated_cache_size_limit=1024
    video=PrefillGraph(model.mot.prefill_video_cache_tensor)
    model.mot.prefill_video_cache_tensor=video
    model.encode_prompt=PromptCache(model.encode_prompt)
    print('MODEL_READY',out.name,flush=True)
    return model,video,meta


def measure(infer,kw):
    torch.cuda.synchronize();start=time.perf_counter()
    a=infer(**kw)['action']
    torch.cuda.synchronize();ms=(time.perf_counter()-start)*1000
    arr=a.float().numpy().copy()
    assert arr.shape==(32,14) and np.isfinite(arr).all()
    return arr,ms


@torch.inference_mode()
def fixed(group,budget,monolithic=False):
    job=ROOT/'jobs'/group
    name=('baseline_' if monolithic else 'budget_')+str(budget)
    out=job/name
    if checked(out):print('STAGE_ALREADY_COMPLETE',name,flush=True);return
    out.mkdir(parents=True,exist_ok=True)
    assert checked(job/'inputs')
    records=read(job/'inputs/INPUTS.json')
    model,video,meta=setup(out)
    plan=read(ROOT/'SCHEDULES.json')['budgets'][str(budget)]
    if monolithic:
        loop=GraphLoop(ActionLoop(model,mask=None if budget==0 else plan['mask'],compiled=True))
    else:
        loop=OnlineRouter(model,{str(budget):plan},lambda f,t:budget)
        loop.force_budget=budget
    infer=adapt_infer(model,loop)
    warmed=set()
    for s in records:
        kw=inputs(s)
        if kw['prompt'] in warmed:continue
        print('WARMUP_START',group,name,s['id'],flush=True)
        a=infer(**kw)['action'].clone()
        assert torch.isfinite(a).all() and torch.equal(a,infer(**kw)['action'])
        warmed.add(kw['prompt'])
    if monolithic:loop.allow_capture=False
    else:loop.freeze()
    video.graph.allow_capture=False
    before=counters();n=len(records)
    actions=np.empty((n,32,14),dtype=np.float32);walls=np.empty((n,3),dtype=float)
    features=np.empty((n,19),dtype=np.float32)
    for s in records:
        i=s['id'];kw=inputs(s)
        for rep in range(3):
            arr,ms=measure(infer,kw);walls[i,rep]=ms
            if rep==0:
                actions[i]=arr
                if not monolithic:features[i]=loop.last_features
            else:assert np.array_equal(actions[i],arr),(name,i)
        if i%40==0:
            print('FIXED_PROGRESS',group,name,i,n,flush=True)
            with (out/'partial.tmp').open('wb') as f:np.savez(f,actions=actions[:i+1],wall_ms=walls[:i+1])
            (out/'partial.tmp').replace(out/'partial.npz')
    assert counters()==before,'Compilation during measurement'
    assert not counters().get('graph_break',{})
    # Same-schedule eager gate on every episode anchor, outside timing.
    gates=[]
    eager=ActionLoop(model,mask=None if budget==0 else plan['mask'],compiled=False)
    model._audit_runner=eager
    for s in records:
        if s['sequence_index']!=0:continue
        a=infer(**inputs(s))['action'].float().numpy();d=a-actions[s['id']]
        rmse=float(np.sqrt(np.mean(d*d)));mx=float(np.abs(d).max())
        assert rmse<=.02 and mx<=.25,(name,s['id'],rmse,mx)
        gates.append(dict(state_id=s['id'],rmse32=rmse,max_abs=mx))
    np.savez(out/'sweep.npz',actions=actions,wall_ms=walls)
    files=['sweep.npz','GATES.json','RUNTIME.json']
    if not monolithic:
        assert np.isfinite(features).all()
        np.save(out/'features.npy',features);files.append('features.npy')
    dump(out/'GATES.json',gates)
    meta.update(group=group,budget=budget,monolithic=monolithic,states=n,
        layer_calls=300-plan['skipped'],compiler_before=before,compiler_after_measurement=before,
        input_manifest_sha256=sha(job/'inputs/INPUTS.json'),
        latency_scope='infer_action through CPU action return; segmented fixed includes19scalar feature transfer but trivial forced decision')
    dump(out/'RUNTIME.json',meta);seal(out,files)
    print('FIXED_COMPLETE',group,name,n,flush=True)


@torch.inference_mode()
def online():
    job=ROOT/'jobs/test';out=job/'online'
    if checked(out):return
    assert checked(ROOT/'selector')
    artifact=read(ROOT/'selector/SELECTOR.json')
    assert artifact['schedules_sha256']==sha(ROOT/'SCHEDULES.json')
    assert checked(job/'inputs')
    records=read(job/'inputs/INPUTS.json');n=len(records)
    fixed_actions=[]
    for b in BUDGETS:
        assert checked(job/f'budget_{b}')
        with np.load(job/f'budget_{b}/sweep.npz') as x:fixed_actions.append(x['actions'])
    fixed_actions=np.stack(fixed_actions,axis=1)
    target_features=np.load(job/'budget_0/features.npy')
    out.mkdir(parents=True,exist_ok=True)
    model,video,meta=setup(out)
    selector=Selector(artifact)
    loop=OnlineRouter(model,read(ROOT/'SCHEDULES.json')['budgets'],selector)
    infer=adapt_infer(model,loop)
    warmed=set();prefix_checks=[]
    for s in records:
        kw=inputs(s)
        if kw['prompt'] in warmed:continue
        for b in BUDGETS:
            print('ONLINE_WARMUP',s['id'],b,flush=True)
            loop.force_budget=b
            a=infer(**kw)['action'].float().numpy()
            d=a-fixed_actions[s['id'],BUDGETS.index(b)]
            # Core numerical equivalence is required before labels can guide routing.
            assert np.array_equal(a,fixed_actions[s['id'],BUDGETS.index(b)]),('prefix/suffix parity',s['id'],b,float(np.abs(d).max()))
            assert np.array_equal(loop.last_features,target_features[s['id']]),('feature parity',s['id'],b)
            prefix_checks.append(dict(state_id=s['id'],budget=b,max_abs=float(np.abs(d).max())))
            print('ONLINE_GRAPH_READY',b,'allocated_gib',round(torch.cuda.memory_allocated()/2**30,3),flush=True)
        warmed.add(kw['prompt'])
    loop.freeze();video.graph.allow_capture=False
    before=counters();loop.force_budget=None
    actions=np.empty((n,len(TOLERANCES),32,14),dtype=np.float32)
    walls=np.empty((n,len(TOLERANCES),3),dtype=float)
    choices=np.empty((n,len(TOLERANCES)),dtype=int)
    rng=np.random.default_rng(20261025)
    for i,s in enumerate(records):
        kw=inputs(s)
        for rep in range(3):
            for j in rng.permutation(len(TOLERANCES)):
                loop.tolerance=TOLERANCES[j]
                arr,ms=measure(infer,kw);b=loop.last_budget;walls[i,j,rep]=ms
                assert np.array_equal(arr,fixed_actions[i,BUDGETS.index(b)]),('online action parity',i,b)
                assert np.array_equal(loop.last_features,target_features[i]),('online feature parity',i)
                if rep==0:actions[i,j]=arr;choices[i,j]=b
                else:assert choices[i,j]==b and np.array_equal(actions[i,j],arr)
        if i%40==0:print('ONLINE_PROGRESS',i,n,flush=True)
    # One actual randomized control per tolerance, exact budget histogram; predictor
    # is still evaluated and charged before selecting the overridden suffix.
    random_choices=np.empty_like(choices);random_walls=np.empty_like(walls)
    for j,tol in enumerate(TOLERANCES):
        random_choices[:,j]=rng.permutation(choices[:,j]);loop.tolerance=tol
        for i,s in enumerate(records):
            kw=inputs(s);b=int(random_choices[i,j]);loop.force_budget=b
            for rep in range(3):
                arr,ms=measure(infer,kw);random_walls[i,j,rep]=ms
                assert np.array_equal(arr,fixed_actions[i,BUDGETS.index(b)])
        print('ONLINE_RANDOM_COMPLETE',tol,flush=True)
    assert counters()==before,'Compilation during online measurement'
    np.savez(out/'online.npz',actions=actions,wall_ms=walls,choices=choices,
        random_choices=random_choices,random_wall_ms=random_walls,tolerances=np.asarray(TOLERANCES))
    dump(out/'GATES.json',prefix_checks)
    meta.update(states=n,selector_sha256=sha(ROOT/'selector/SELECTOR.json'),captures=loop.capture_counts(),
        compiler_before=before,compiler_after=counters(),
        latency_scope='Complete infer_action including video/action, probe reductions,19scalar D2H,CPU risk prediction and lookup, graph-boundary copies,CPU action return; excludes input decoding/H2D and setup',sr_measured=False)
    dump(out/'RUNTIME.json',meta);seal(out,['online.npz','GATES.json','RUNTIME.json'])
    print('ONLINE_COMPLETE',n,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',choices=['development','test'],required=True)
    p.add_argument('--stage',choices=['budget','baseline','online'],required=True)
    p.add_argument('--budget',type=int,choices=BUDGETS)
    args=p.parse_args();verify()
    try:
        if args.stage=='online':online()
        else:fixed(args.group,args.budget,args.stage=='baseline')
    except BaseException as e:
        dump(ROOT/'jobs'/args.group/f'FAILURE_{args.stage}_{args.budget}.json',dict(error=repr(e),traceback=traceback.format_exc()))
        raise
