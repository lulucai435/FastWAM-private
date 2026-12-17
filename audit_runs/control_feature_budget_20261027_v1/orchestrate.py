"""Finite independent processes; each stage has durable receipts and diagnostics."""
import os
import subprocess
import sys
import time
import traceback
from experiment import *

def main():
    verify();job=ROOT/'jobs/pilot';attempt=os.environ['PILOT_ATTEMPT']
    stages=[('decode_development','decode_data.py',[],dict(AUDIT_GROUP='development'),1800),
        ('collect_development','collect.py',['development'],{},7200),
        ('fit','fit.py',[],{},3600),
        ('decode_test','decode_data.py',[],dict(AUDIT_GROUP='test'),1800),
        ('collect_test','collect.py',['test'],{},3600),
        ('evaluate','evaluate.py',[],{},1800),
        ('intervene','intervene.py',[],{},7200),
        ('report','report.py',[],{},120)]
    for name,script,args,extra,limit in stages:
        if name=='decode_test':assert checked(ROOT/'fit')
        log=job/'attempts'/attempt/f'{name}.log';log.parent.mkdir(parents=True,exist_ok=True)
        dump(job/'STAGE.json',dict(stage=name,attempt=attempt,log=str(log)))
        print('STAGE_START',name,flush=True);start=time.monotonic()
        with log.open('w') as f:
            proc=subprocess.Popen([sys.executable,'-u',str(ROOT/script),*args],
                cwd=BASE/'source',env=dict(os.environ,**extra),stdout=f,stderr=subprocess.STDOUT)
            try:
                while True:
                    try:code=proc.wait(timeout=30);break
                    except subprocess.TimeoutExpired:
                        elapsed=time.monotonic()-start
                        print('STAGE_HEARTBEAT',name,int(elapsed),'log',log,flush=True)
                        if elapsed>limit:raise TimeoutError(f'{name} exceeds {limit}s')
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
        dump(job/'attempts'/attempt/f'{name}.exit.json',dict(returncode=code,wall_s=time.monotonic()-start))
        assert code==0,f'{name} failed: {log}'
    assert checked(ROOT/'evaluation') and checked(ROOT/'interventions')
    dump(job/'COMPLETE.json',dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),
        evaluation=str(ROOT/'evaluation/RESULTS.json'),interventions=str(ROOT/'interventions/RESULTS.json'),
        sr_measured=False,latency_measured=False))
    print('PILOT_COMPLETE',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as e:
        dump(ROOT/'jobs/pilot'/f'FAILURE_{os.environ.get("PILOT_ATTEMPT","unknown")}.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
