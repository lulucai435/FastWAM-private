"""Fresh process per method; identical inputs, native eager reference and CG checks."""
import argparse
import random
import time
from pathlib import Path
import numpy as np
import torch
from common import (verify,checked,finish,read,dump,states,make_loop,csv_write,sha)
from model_io import load_model,inputs,deviation,counters
from legacy_runtime import GraphLoop,TimedLoop,adapt_infer


def record(action,ref,s,check):
    d=deviation(action,ref);assert d['finite']
    return dict(state_id=s['id'],task_index=s['task_index'],phase=s['rollout_phase'],check=check,**d)


def execution_gate(d):
    # Same tolerances as the prior compile/graph audit, not a task-quality gate.
    assert d['rmse']<=.02 and d['max_abs']<=.25, d


@torch.inference_mode()
def run(attempt,method,mode):
    verify();checked(attempt/'selection');checked(attempt/'calibration')
    selection=read(attempt/'selection/selection.json')
    assert method in selection['test_methods']
    assert sha(attempt/'calibration/schedules.json')==selection['schedules_sha256']
    plans=read(attempt/'calibration/schedules.json')
    out=attempt/'benchmarks'/f'{mode}_{method}';out.mkdir(parents=True,exist_ok=False)
    model,meta=load_model(out)
    selected=states('test');kwargs=[inputs(s) for s in selected]
    isref=mode=='eager' and method=='full'
    reference_dir=attempt/'benchmarks/eager_full'
    if not isref:
        checked(reference_dir)
        assert read(reference_dir/'runtime_config.json')['gpu_inventory']==meta['gpu_inventory']
        references=np.load(reference_dir/'actions.npz',allow_pickle=False)
    compiled=mode=='compile_graph'
    loop=make_loop(model,method,plans,compiled=compiled)
    graph=GraphLoop(loop) if compiled else None
    timer=TimedLoop(graph or loop)
    adapted=adapt_infer(model,timer)
    infer=model.infer_action if isref else adapted
    checks=[];outputs={}
    started=time.perf_counter()
    for s,kw in zip(selected,kwargs):
        for _ in range(3): action=infer(**kw)['action']
        outputs[str(s['id'])]=action.numpy().copy()
        ref=action if isref else torch.from_numpy(references[str(s['id'])])
        checks.append(record(action,ref,s,'paired_full_eager'))
        if method=='full':execution_gate(checks[-1])
        if isref:
            bridge=adapted(**kw)['action']
            assert torch.equal(bridge,action),'adapter differs from native'
        print('WARMUP',mode,method,s['id'],flush=True)
    torch.cuda.synchronize()
    meta['setup_warmup_seconds']=time.perf_counter()-started
    if compiled:
        graph.allow_capture=False
        eager_loop=make_loop(model,method,plans)
        model._audit_runner=eager_loop
        for s,kw in zip(selected,kwargs):
            expected=adapted(**kw)['action']
            row=record(torch.from_numpy(outputs[str(s['id'])]),expected,s,'same_schedule_eager')
            execution_gate(row);checks.append(row)
        for label,changed in [('fresh_noise',dict(kwargs[0],initial_noise=-kwargs[0]['initial_noise'])),
            ('fresh_observation',dict(kwargs[0],input_image=kwargs[-1]['input_image'],proprio=kwargs[-1]['proprio']))]:
            model._audit_runner=eager_loop;expected=adapted(**changed)['action']
            model._audit_runner=timer;actual=adapted(**changed)['action']
            row=record(actual,expected,selected[0],label);execution_gate(row);checks.append(row)
        model._audit_runner=timer
    dump(out/'numerical_checks.json',checks)
    np.savez(out/'actions.npz',**outputs)
    before=counters();raw=[];coarse=[];rng=random.Random(20261021)
    torch.cuda.reset_peak_memory_stats()
    for rep in range(5):
        order=list(range(len(selected)));rng.shuffle(order)
        for i in order:
            torch.cuda.synchronize();start=time.perf_counter()
            action=infer(**kwargs[i])['action']
            torch.cuda.synchronize();wall=(time.perf_counter()-start)*1000
            assert torch.equal(action,torch.from_numpy(outputs[str(selected[i]['id'])]))
            raw.append(dict(state_id=selected[i]['id'],repeat=rep,wall_ms=wall))
        csv_write(out/'latency.csv',raw)
        print('TIMED',mode,method,rep,flush=True)
    timer.enabled=True
    for rep in range(2):
        for s,kw in zip(selected,kwargs):
            action=adapted(**kw)['action'];torch.cuda.synchronize()
            assert torch.equal(action,torch.from_numpy(outputs[str(s['id'])]))
            coarse.append(dict(state_id=s['id'],repeat=rep,action_ms=timer.elapsed_ms()))
    timer.enabled=False
    assert before==counters(),'compilation occurred during timing'
    assert not counters().get('graph_break',{}),'graph break'
    meta.update(method=method,mode=mode,split='test',manifest_sha256=sha(__import__('common').ROOT/'manifest.json'),
        schedules_sha256=selection['schedules_sha256'],selection_sha256=sha(attempt/'selection/COMPLETE.json'),
        cache_plan=plans.get(method),warmup=3,wall_repetitions=5,action_repetitions=2,
        capture_count=graph.capture_count if graph else 0,capture_seconds=graph.capture_seconds if graph else 0,
        dynamo_before=before,dynamo_after=counters(),peak_memory=torch.cuda.max_memory_allocated(),
        compile_options=loop.compile_options if compiled else None,compile_fullgraph=compiled,
        latency_scope='Full infer_action through CPU action return; no simulator or image preprocessing',
        action_scope='All 10 steps plus scheduler; CUDA Graph includes copies of all live inputs')
    dump(out/'runtime_config.json',meta);csv_write(out/'action_latency.csv',coarse)
    finish(out,['runtime_config.json','CONFIG.yaml','numerical_checks.json','actions.npz','latency.csv','action_latency.csv'],
           method=method,mode=mode,wall_samples=len(raw),action_samples=len(coarse))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--attempt',type=Path,required=True)
    p.add_argument('--method',required=True);p.add_argument('--mode',choices=['eager','compile_graph'],required=True)
    a=p.parse_args();run(a.attempt,a.method,a.mode)
