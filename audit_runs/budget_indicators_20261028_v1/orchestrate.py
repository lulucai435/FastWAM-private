"""Finite staged jobs with fail-fast logs; only validated state receipts resume."""
import os
import subprocess
import sys
import time
import traceback
from experiment import *

def main(lane):
    job=ROOT/'jobs'/lane;attempt=os.environ['PILOT_ATTEMPT']
    stages=[('decode_development','decode_data.py',[],dict(AUDIT_GROUP='development'),1800)]
    if lane=='sensitivity':stages.append(('calibrate','collect.py',[lane,'development','--calibrate'],{},10800))
    stages.extend([('collect_development','collect.py',[lane,'development'],{},10800),
        ('fit','analysis.py',['fit',lane],{},1800),('decode_test','decode_data.py',[],dict(AUDIT_GROUP='test'),1800),
        ('collect_test','collect.py',[lane,'test'],{},7200),('evaluate','analysis.py',['evaluate',lane],{},1800)])
    for name,script,args,extra,limit in stages:
        if name=='decode_test':assert checked(ROOT/'fit'/lane)
        log=job/'attempts'/attempt/f'{name}.log';log.parent.mkdir(parents=True,exist_ok=True)
        dump(job/'STAGE.json',dict(stage=name,attempt=attempt,log=str(log)));print('STAGE_START',name,flush=True)
        start=time.monotonic()
        with log.open('w') as f:
            proc=subprocess.Popen([sys.executable,'-u',str(ROOT/script),*args],cwd=BASE/'source',env=dict(os.environ,**extra),stdout=f,stderr=subprocess.STDOUT)
            try:
                while True:
                    try:code=proc.wait(timeout=30);break
                    except subprocess.TimeoutExpired:
                        elapsed=time.monotonic()-start;print('HEARTBEAT',name,int(elapsed),flush=True)
                        if elapsed>limit:raise TimeoutError(name)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
        dump(job/'attempts'/attempt/f'{name}.exit.json',dict(returncode=code,wall_s=time.monotonic()-start))
        assert code==0,f'{name} failed: {log}'
    assert checked(ROOT/'evaluation'/lane)
    dump(job/'COMPLETE.json',dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),results=str(ROOT/'evaluation'/lane/'RESULTS.json')))
    print('COMPLETE',lane,flush=True)

if __name__=='__main__':
    lane=sys.argv[1];assert lane in LANES
    try:main(lane)
    except BaseException as e:
        dump(ROOT/'jobs'/lane/f'FAILURE_{os.environ.get("PILOT_ATTEMPT","unknown")}.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
