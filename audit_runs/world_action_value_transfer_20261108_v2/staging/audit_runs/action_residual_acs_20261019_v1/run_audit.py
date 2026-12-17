"""Finite sequential orchestration; no automatic GPU retries or job submission."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from protocol import ROOT, dump, read, identity, validate_splits, build_schedules, verified


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--enable-residual-acs-audit',action='store_true',required=True)
    p.add_argument('--attempt',required=True)
    p.add_argument('--diagnostics-from',type=Path)
    a=p.parse_args()
    if not a.attempt.replace('_','').replace('-','').isalnum(): raise ValueError('Unsafe attempt')
    out=ROOT/'attempts'/a.attempt; out.mkdir(parents=True,exist_ok=False)
    dump(out/'ATTEMPT.json',dict(identity=identity(),attempt=a.attempt,started_unix=time.time(),
        diagnostics_from=str(a.diagnostics_from) if a.diagnostics_from else None))
    groups=validate_splits()
    dump(out/'SPLITS.json',{k:[dict(id=s['id'],task_index=s['task_index'],episode_index=s['episode_index'],
        phase=s['rollout_phase'],sha256=s['observation_sha256']) for s in group] for k,group in groups.items()})
    active=[None]; statuses=[]
    def terminate(sig,frame):
        child=active[0]
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGKILL); child.wait()
        dump(out/'INTERRUPTED.json',dict(signal=sig,status='incomplete'))
        raise SystemExit(128+sig)
    signal.signal(signal.SIGTERM,terminate); signal.signal(signal.SIGINT,terminate)

    def run(label,script,args,timeout=1800):
        command=[sys.executable,'-u',str(ROOT/script),'--enable-residual-acs-audit','--attempt-dir',str(out),*args]
        dump(out/'CURRENT_STAGE.json',dict(stage=label,started_unix=time.time(),command=command))
        started=time.time()
        with (out/f'{label}.log').open('w') as log:
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            active[0]=child
            try: rc=child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGTERM)
                try: child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL); child.wait()
                rc=-1
        active[0]=None
        statuses.append(dict(stage=label,returncode=rc,elapsed_seconds=time.time()-started,command=command))
        dump(out/'stage_status.json',statuses)
        print('STAGE_EXIT',label,rc,flush=True)
        if rc!=0: raise RuntimeError(f'{label} failed; see durable stage log')

    def collect(split):
        args=['--phase','collect','--split',split]
        if a.diagnostics_from: args+=['--diagnostics-from',str(a.diagnostics_from)]
        run('collect_'+split,'diagnostics.py',args)

    def bench(split,mode,method='full',fraction=0):
        args=['--split',split,'--mode',mode,'--method',method,'--fraction',str(fraction)]
        if method!='full': args+=['--schedule-file',str(out/'schedules'/f'{method}_{fraction}.json')]
        run(f'bench_{split}_{mode}_{method}_{fraction}','benchmark.py',args)

    try:
        collect('calibration')
        build_schedules(out)
        print('SCHEDULES_SEALED',flush=True)
        collect('validation')
        run('evaluate_validation','diagnostics.py',['--phase','evaluate','--split','validation'])
        bench('validation','eager')
        bench('validation','compile_graph')
        for f in [25,50]:
            for method in ['fixed','global']: bench('validation','compile_graph',method,f)
        run('select','analyze.py',['--phase','select'])
        assert verified(out/'selection')
        candidate=read(out/'selection'/'candidate.json')['candidate']
        if candidate:
            collect('test')
            bench('test','eager')
            bench('test','compile_graph')
            for method in ['fixed','global']: bench('test','compile_graph',method,candidate['fraction'])
        run('report','analyze.py',['--phase','report'])
        dump(out/'FINISHED.json',dict(identity=identity(),status='completed',candidate=candidate,
            completed_unix=time.time(),report=str(out/'REPORT.md')))
        print('AUDIT_FINISHED',out,flush=True)
    except BaseException as e:
        dump(out/'INCOMPLETE.json',dict(error=repr(e),completed_stages=len(statuses)))
        raise


if __name__=='__main__': main()
