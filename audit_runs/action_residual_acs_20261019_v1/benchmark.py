"""One fresh process per measured method; no hooks or feature copies in timing."""
import argparse
from pathlib import Path
import random
import time
import traceback
import numpy as np
import torch
from protocol import (states, read, dump, csv_write, load_schedule, seal, verified,
                      identity, sha)
from model_io import load_model, inputs, deviation, counters
from runtime import ActionLoop, GraphLoop, TimedLoop, adapt_infer


def name(mode,method,fraction):
    return f'{mode}_{method}'+(f'_{fraction}' if fraction else '')


def numerical_row(action,ref,state,check):
    result=deviation(action,ref)
    assert result['finite']
    delta=action.float()-ref.float()
    return dict(state_id=state['id'],task_index=state['task_index'],phase=state['rollout_phase'],check=check,
        **result,per_dimension_rmse=delta.square().mean(0).sqrt().tolist(),
        per_dimension_mean_abs=delta.abs().mean(0).tolist(),per_dimension_max_abs=delta.abs().amax(0).tolist())


def execution_gate(row):
    assert row['finite'] and row['max_abs']<=.25 and row['rmse']<=.02,row


@torch.inference_mode()
def run(args):
    attempt=args.attempt_dir
    assert verified(attempt/'schedules')
    if args.split=='test':
        assert verified(attempt/'selection')
        candidate=read(attempt/'selection'/'candidate.json')['candidate']
        assert candidate is not None
        if args.method!='full':
            assert args.fraction==candidate['fraction']
    method_name=name(args.mode,args.method,args.fraction)
    parent=attempt/'benchmarks'/args.split
    out=parent/method_name; out.mkdir(parents=True,exist_ok=False)
    try:
        model,runtime=load_model(out)
        selected=states(args.split)
        kwargs=[inputs(s) for s in selected]
        is_reference=args.mode=='eager' and args.method=='full'
        if is_reference:
            references=None
        else:
            refdir=parent/'eager_full'; assert verified(refdir)
            assert read(refdir/'runtime_config.json')['gpu_inventory']==runtime['gpu_inventory']
            references=np.load(refdir/'actions.npz',allow_pickle=False)
        if args.method=='full':
            assert args.fraction==0 and args.schedule_file is None
            mask,schedule_hash=None,None
        else:
            assert args.fraction in (25,50) and args.schedule_file is not None
            spec=read(args.schedule_file)
            assert spec['method']==args.method and spec['nominal_skip_percent']==args.fraction
            assert args.schedule_file.resolve()==(attempt/'schedules'/f'{args.method}_{args.fraction}.json').resolve()
            mask,schedule_hash=load_schedule(args.schedule_file)
        compiled=args.mode=='compile_graph'
        loop=ActionLoop(model,mask=mask,compiled=compiled)
        graph=GraphLoop(loop) if compiled else None
        timer=TimedLoop(graph or loop)
        adapted=adapt_infer(model,timer)
        infer=model.infer_action if is_reference else adapted
        runtime.update(method=method_name,mode=args.mode,schedule_method=args.method,fraction=args.fraction,
            split=args.split,schedule_sha256=schedule_hash,compile_options=loop.compile_options if compiled else None,
            compile_fullgraph=compiled,compile_dynamic=False,warmup_per_state=3,repetitions=5,coarse_repetitions=2,
            action_scope='Ten denoiser steps plus scheduler updates; Graph includes all live input copies',
            capture_time_scope='Buffer cloning, compile/stream warmup, synchronization and capture combined',
            skipped_invocations=sum(map(sum,mask)) if mask else 0)
        dump(out/'runtime_config.json',runtime)
        checks=[]; outputs={}
        torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        for s,kw in zip(selected,kwargs):
            for _ in range(3): action=infer(**kw)['action']
            outputs[str(s['id'])]=action.numpy().copy()
            reference=action if is_reference else torch.from_numpy(references[str(s['id'])])
            record=numerical_row(action,reference,s,'paired_full_eager')
            checks.append(record)
            if args.method=='full': execution_gate(record)
            if is_reference:
                bridge=adapted(**kw)['action']
                rec=numerical_row(bridge,action,s,'adapter_vs_original'); checks.append(rec)
                assert rec['max_abs']==0
            print('WARMUP',method_name,s['id'],flush=True)
        torch.cuda.synchronize()
        runtime['setup_warmup_seconds']=time.perf_counter()-started
        from torch._dynamo.utils import compile_times
        runtime['compile_times']=compile_times(repr='str')
        runtime['capture_setup_seconds']=graph.capture_seconds if graph else 0.
        runtime['capture_count']=graph.capture_count if graph else 0
        runtime['setup_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
        runtime['setup_peak_reserved_bytes']=torch.cuda.max_memory_reserved()
        if graph:
            graph.allow_capture=False
            eager_loop=ActionLoop(model,mask=mask)
            # Every held-out state gets a same-schedule execution check.
            model._audit_runner=eager_loop
            for s,kw in zip(selected,kwargs):
                expected=adapted(**kw)['action']
                actual=torch.from_numpy(outputs[str(s['id'])])
                record=numerical_row(actual,expected,s,'same_schedule_eager')
                execution_gate(record); checks.append(record)
            for label,changed in [('fresh_noise',dict(kwargs[0],initial_noise=-kwargs[0]['initial_noise'])),
                ('fresh_observation',dict(kwargs[0],input_image=kwargs[-1]['input_image'],proprio=kwargs[-1]['proprio']))]:
                model._audit_runner=eager_loop; expected=adapted(**changed)['action']
                model._audit_runner=timer; actual=adapted(**changed)['action']
                record=numerical_row(actual,expected,selected[0],label)
                execution_gate(record); checks.append(record)
            model._audit_runner=timer
        dump(out/'numerical_checks.json',checks)
        csv_write(out/'numerical_checks.csv',[{k:v for k,v in c.items() if not k.startswith('per_dimension')} for c in checks])
        np.savez(out/'actions.npz',**outputs)
        runtime['dynamo_before_timing']=counters()
        torch.cuda.reset_peak_memory_stats()
        raw=[]; coarse=[]; rng=random.Random(20261019)
        for rep in range(5):
            order=list(range(36)); rng.shuffle(order)
            for i in order:
                torch.cuda.synchronize(); started=time.perf_counter()
                action=infer(**kwargs[i])['action']
                torch.cuda.synchronize(); elapsed=(time.perf_counter()-started)*1000
                assert torch.equal(action,torch.from_numpy(outputs[str(selected[i]['id'])])), 'Output changed across calls'
                raw.append(dict(method=method_name,split=args.split,state_id=selected[i]['id'],repeat=rep,wall_ms=elapsed))
            csv_write(out/'latency_results.csv',raw)
            print('TIMED',method_name,rep,flush=True)
        timer.enabled=True
        for rep in range(2):
            for s,kw in zip(selected,kwargs):
                torch.cuda.synchronize(); started=time.perf_counter()
                action=adapted(**kw)['action']
                torch.cuda.synchronize(); wall=(time.perf_counter()-started)*1000
                assert torch.equal(action,torch.from_numpy(outputs[str(s['id'])]))
                coarse.append(dict(method=method_name,split=args.split,state_id=s['id'],repeat=rep,
                    instrumented_wall_ms=wall,action_dit_ms=timer.elapsed_ms()))
        timer.enabled=False
        csv_write(out/'action_latency_results.csv',coarse)
        runtime['dynamo_after_timing']=counters()
        assert runtime['dynamo_before_timing']==runtime['dynamo_after_timing'], 'Compiler activity during timing'
        assert not counters().get('graph_break',{})
        runtime['graph_breaks']=counters().get('graph_break',{})
        runtime['steady_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
        runtime['steady_peak_reserved_bytes']=torch.cuda.max_memory_reserved()
        runtime['status']='complete'
        dump(out/'runtime_config.json',runtime)
        seal(out,['runtime_config.json','CONFIG.yaml','actions.npz','numerical_checks.json','numerical_checks.csv',
                  'latency_results.csv','action_latency_results.csv'],wall_samples=180,coarse_samples=72,
                  split=args.split,method=method_name,schedule_sha256=schedule_hash)
    except BaseException as e:
        dump(out/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()))
        raise


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--enable-residual-acs-audit',action='store_true',required=True)
    p.add_argument('--attempt-dir',type=Path,required=True)
    p.add_argument('--split',choices=['validation','test'],required=True)
    p.add_argument('--mode',choices=['eager','compile_graph'],required=True)
    p.add_argument('--method',choices=['full','fixed','global'],required=True)
    p.add_argument('--fraction',type=int,choices=[0,25,50],default=0)
    p.add_argument('--schedule-file',type=Path)
    run(p.parse_args())


if __name__=='__main__': main()
