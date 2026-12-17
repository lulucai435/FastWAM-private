"""One bounded producer+consumer job and one resumable fixed-budget job."""
import os
import signal
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path
from submit import ROOT,verify,write

STATIC=ROOT.parent/'global_static25_75_rollout_20261027_v1'
ORIGINAL=ROOT.parent/'global_dynamic_rollout_20261026_v1'

def phases(name):
    assert name in ('global25','global75')
    if name=='global25':return [('canonical_full','producer_worker.sh','2'),('fixed_global25','static_worker.sh','0')]
    return [('fixed_global75','static_worker.sh','1')]

def stop(signum,frame):raise RuntimeError(f'Received signal {signum}')

def main(name):
    verify();attempt=str(uuid.uuid4());job=ROOT/'jobs'/name
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    phase='initialization'
    try:
        for phase,script,shard in phases(name):
            log=job/'attempts'/attempt/f'{phase}.log';log.parent.mkdir(parents=True,exist_ok=True)
            write(job/'STAGE.json',dict(phase=phase,attempt=attempt,log=str(log),state='RUNNING'))
            start=time.monotonic();print('PHASE_START',name,phase,flush=True)
            with log.open('w') as f:
                env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
                proc=subprocess.Popen(['bash',str(ROOT/script),shard],stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                try:
                    while True:
                        try:code=proc.wait(timeout=30);break
                        except subprocess.TimeoutExpired:
                            elapsed=time.monotonic()-start;print('HEARTBEAT',name,phase,int(elapsed),flush=True)
                            write(job/'HEARTBEAT.json',dict(phase=phase,elapsed_s=elapsed,attempt=attempt))
                            if elapsed>39600:raise TimeoutError('Phase exceeded11h; overall job limit12h')
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid,signal.SIGTERM)
                        try:proc.wait(timeout=30)
                        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            write(job/'attempts'/attempt/f'{phase}.exit.json',dict(returncode=code,wall_s=time.monotonic()-start))
            assert code==0,f'{phase} failed: {log}'
            if phase=='canonical_full':
                assert all((ORIGINAL/'pairs/put_bottles_dustbin'/f'{i:04d}.json').exists() for i in range(20))
            print('PHASE_COMPLETE',phase,flush=True)
        write(job/'COMPLETE.json',dict(attempt=attempt,method=name+'_cg',original_completion=str(STATIC/'jobs'/('0' if name=='global25' else '1')/'COMPLETE.json')))
    except BaseException as e:
        write(job/'FAILURE.json',dict(phase=phase,error=repr(e),traceback=traceback.format_exc(),attempt=attempt));raise

if __name__=='__main__':main(sys.argv[1])
