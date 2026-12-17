"""Run one GPU graph family per process, retaining verified completed phases."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'dynamic_cache_budget_20261025_v1'
sys.path.insert(0,str(SOURCE))
from common import read,dump,sha,BUDGETS


def verify():
    for p,h in read(ROOT/'MANIFEST.json')['files'].items():
        assert sha(p)==h,p


def checked(folder):
    if not (folder/'COMPLETE.json').exists():return False
    receipt=read(folder/'COMPLETE.json')
    assert receipt['recovery_manifest_sha256']==sha(ROOT/'MANIFEST.json')
    for f,h in receipt['files'].items():assert sha(folder/f)==h,f
    return True


def seal(folder,files):
    dump(folder/'COMPLETE.json',dict(recovery_manifest_sha256=sha(ROOT/'MANIFEST.json'),
        files={f:sha(folder/f) for f in files}))


def phase(kind):
    import numpy as np
    import torch
    from model_io import load_model,inputs,counters
    from runtime import ActionLoop,GraphLoop,adapt_infer
    from video_policy import PrefillGraph,PromptCache
    verify()
    out=ROOT/'phases'/kind
    if checked(out):
        print('PHASE_ALREADY_COMPLETE',kind,flush=True);return
    out.mkdir(parents=True,exist_ok=True)
    records=read(ROOT/'INPUTS.json')
    with torch.inference_mode():
        model,meta=load_model(out)
        print('MODEL_LOADED',kind,flush=True)
        video=PrefillGraph(model.mot.prefill_video_cache_tensor)
        model.mot.prefill_video_cache_tensor=video
        model.encode_prompt=PromptCache(model.encode_prompt)
        if kind=='features':
            from features import Probe,ProbeDone,WorldTap,observation_features
            tap=WorldTap(video)
            model.mot.prefill_video_cache_tensor=tap
            probe=Probe(model)
            infer=adapt_infer(model,probe.run)
            features=[];previous=None;episode=None
            for s in records:
                if s['episode_index']!=episode:
                    episode=s['episode_index'];previous=None
                kw=inputs(s)
                try:infer(**kw)
                except ProbeDone:pass
                else:raise AssertionError('Probe did not stop')
                f,previous=observation_features(kw['input_image'],kw['proprio'],tap.current,previous)
                f.update(probe.values());features.append(f)
                if s['id']%40==0:
                    dump(out/'partial_features.json',features)
                    print('CAUSAL_FEATURES',s['id'],len(records),flush=True)
            dump(out/'FEATURES.json',features)
            files=['FEATURES.json','RUNTIME.json']
        else:
            budget=int(kind)
            mask=None if budget==0 else read(SOURCE/'SCHEDULES.json')['budgets'][kind]['mask']
            loop=GraphLoop(ActionLoop(model,mask=mask,compiled=True))
            infer=adapt_infer(model,loop)
            actions=np.empty((len(records),32,14),dtype=np.float32)
            wall=np.empty((len(records),3),dtype=np.float64)
            warmed=set()
            for s in records:
                kw=inputs(s)
                if kw['prompt'] in warmed:continue
                print('WARMUP_START',kind,s['id'],flush=True)
                a=infer(**kw)['action'].clone()
                assert torch.isfinite(a).all() and torch.equal(a,infer(**kw)['action'])
                warmed.add(kw['prompt'])
                print('WARMED',kind,s['id'],len(warmed),flush=True)
            loop.allow_capture=False;video.graph.allow_capture=False
            before=counters()
            for s in records:
                i=s['id'];kw=inputs(s)
                for rep in range(3):
                    torch.cuda.synchronize();start=time.perf_counter()
                    a=infer(**kw)['action']
                    torch.cuda.synchronize();wall[i,rep]=(time.perf_counter()-start)*1000
                    arr=a.float().numpy().copy()
                    assert arr.shape==(32,14) and np.isfinite(arr).all()
                    if rep==0:actions[i]=arr
                    else:assert np.array_equal(arr,actions[i]),(i,budget)
                if i%40==0:
                    print('SWEEP_PROGRESS',kind,i,len(records),flush=True)
                    with (out/'partial.tmp').open('wb') as f:
                        np.savez(f,actions=actions[:i+1],wall_ms=wall[:i+1])
                    (out/'partial.tmp').replace(out/'partial.npz')
            assert counters()==before,'Recompilation during timing'
            assert not counters().get('graph_break',{})
            np.savez(out/'sweep.npz',actions=actions,wall_ms=wall)
            gates=[]
            model._audit_runner=ActionLoop(model,mask=mask)
            for s in records:
                if s['sequence_index']!=0:continue
                a=infer(**inputs(s))['action'].float().numpy()
                d=a-actions[s['id']]
                rmse=float(np.sqrt(np.mean(d*d)));mx=float(np.abs(d).max())
                assert rmse<=.02 and mx<=.25,(s['id'],budget,rmse,mx)
                gates.append(dict(id=s['id'],budget=budget,rmse32=rmse,max_abs=mx))
            dump(out/'GATES.json',gates)
            meta.update(action_captures=loop.capture_count,compiler_before=before,compiler_after_timing=counters())
            files=['sweep.npz','GATES.json','RUNTIME.json']
        meta.update(kind=kind,input_manifest_sha256=sha(ROOT/'INPUTS.json'),
            latency_scope='Candidate-only inference; budgets measured in separate sequential processes, not interleaved',
            compile_threads=os.environ.get('TORCHINDUCTOR_COMPILE_THREADS'),sr_measured=False)
        dump(out/'RUNTIME.json',meta)
        seal(out,files)
        print('PHASE_COMPLETE',kind,flush=True)


def assemble():
    import numpy as np
    out=ROOT/'assembled';out.mkdir(exist_ok=True)
    (out/'inputs').mkdir(exist_ok=True)
    actions=[];walls=[];gates=[];runtime={}
    for b in BUDGETS:
        p=ROOT/'phases'/str(b);assert checked(p)
        with np.load(p/'sweep.npz') as x:
            actions.append(x['actions']);walls.append(x['wall_ms'])
        gates.extend(read(p/'GATES.json'));runtime[str(b)]=read(p/'RUNTIME.json')
    assert checked(ROOT/'phases/features')
    # Never silently merge timings taken on different workers after a recovery.
    assert len({x['gpu_inventory'] for x in runtime.values()})==1,'Different GPUs across phases; remeasure timing before analysis'
    np.savez(out/'sweep.npz',actions=np.stack(actions,axis=1),wall_ms=np.stack(walls,axis=1),budgets=np.asarray(BUDGETS))
    shutil.copyfile(ROOT/'INPUTS.json',out/'inputs/INPUTS.json')
    dump(out/'inputs/COMPLETE.json',dict(input_manifest_sha256=sha(ROOT/'INPUTS.json'),states=len(read(ROOT/'INPUTS.json'))))
    shutil.copyfile(ROOT/'phases/features/FEATURES.json',out/'FEATURES.json')
    dump(out/'GATES.json',gates)
    dump(out/'RUNTIME.json',dict(phases=runtime,execution_amendment=read(ROOT/'AMENDMENT.json')))
    files=['sweep.npz','FEATURES.json','GATES.json','RUNTIME.json','inputs/INPUTS.json','inputs/COMPLETE.json']
    dump(out/'COMPLETE.json',dict(files={f:sha(out/f) for f in files},manifest_sha256=sha(SOURCE/'MANIFEST.json'),
        recovery_manifest_sha256=sha(ROOT/'MANIFEST.json')))
    from analyze import main as analyze
    analyze(out)
    dump(ROOT/'RESULT.json',dict(status='analyzed',attempt=str(out),report=str(out/'REPORT.md')))


def orchestrate():
    verify()
    for kind in ['0','25','50','75','features']:
        if checked(ROOT/'phases'/kind):continue
        started=time.time()
        p=subprocess.Popen([sys.executable,str(ROOT/'recovery.py'),'--phase',kind])
        while True:
            try:
                code=p.wait(timeout=30);break
            except subprocess.TimeoutExpired:
                info=dict(phase=kind,pid=p.pid,elapsed_seconds=round(time.time()-started))
                for name in ('memory.current','memory.peak','memory.events'):
                    path=Path('/sys/fs/cgroup')/name
                    if path.exists():info[name]=path.read_text().strip()
                with (ROOT/'resources.jsonl').open('a') as f:f.write(json.dumps(info)+'\n')
                print('PHASE_HEARTBEAT',json.dumps(info),flush=True)
        dump(ROOT/f'EXIT_{kind}.json',dict(phase=kind,returncode=code,elapsed_seconds=time.time()-started))
        if code:raise RuntimeError(f'Phase {kind} exited {code}; see EXIT_{kind}.json and resources.jsonl')
        assert checked(ROOT/'phases'/kind)
    assemble()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['0','25','50','75','features'])
    args=p.parse_args()
    try:
        phase(args.phase) if args.phase else orchestrate()
    except BaseException as e:
        dump(ROOT/f'FAILURE_{args.phase or "orchestrator"}.json',dict(error=repr(e),traceback=traceback.format_exc()))
        raise
