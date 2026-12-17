"""Bounded sequential dependency recovery and unchanged Global60 continuation."""
import os
import signal
import subprocess
import sys
import time
import traceback
import uuid
from retry_common import *

def stop(signum,frame):raise RuntimeError(f'Received signal {signum}')
def phases(shard):
    assert shard in (2,3)
    result=[]
    if shard==3:result.append(('canonical_full',ROOT/'producer_worker.sh','2'))
    result.append(('global60',ROOT/'global60_worker.sh',str(shard)))
    return result
def main(shard):
    verify();attempt=str(uuid.uuid4());job=ROOT/'jobs'/str(shard)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    phase='initialization'
    try:
        for phase,script,arg in phases(shard):
            # Existing worker checks all20 Full receipts before deciding to skip.
            log=job/'attempts'/attempt/f'{phase}.log';log.parent.mkdir(parents=True,exist_ok=True)
            write(job/'STAGE.json',dict(phase=phase,attempt=attempt,log=str(log),state='RUNNING'))
            start=time.monotonic()
            with log.open('w') as output:
                proc=subprocess.Popen(['bash',str(script),arg],stdout=output,stderr=subprocess.STDOUT,
                    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),start_new_session=True)
                try:
                    while True:
                        try:code=proc.wait(timeout=30);break
                        except subprocess.TimeoutExpired:
                            elapsed=time.monotonic()-start
                            write(job/'HEARTBEAT.json',dict(phase=phase,elapsed_s=elapsed,attempt=attempt))
                            print('HEARTBEAT',shard,phase,int(elapsed),flush=True)
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid,signal.SIGTERM)
                        try:proc.wait(timeout=30)
                        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            write(job/'attempts'/attempt/f'{phase}.exit.json',dict(returncode=code,wall_s=time.monotonic()-start))
            assert code==0,f'{phase} failed; inspect {log}'
            if phase=='canonical_full':
                assert all((CANONICAL/'pairs/put_bottles_dustbin'/f'{i:04d}.json').exists() for i in range(20))
            print('PHASE_COMPLETE',shard,phase,flush=True)
        completed=PARENT/'jobs'/str(shard)/'COMPLETE.json'
        receipt=read(completed)
        assert receipt['manifest_sha256']==sha(PARENT/'MANIFEST.json') and receipt['rollouts']==60
        write(job/'COMPLETE.json',dict(attempt=attempt,original_completion=str(completed),
            original_completion_sha256=sha(completed),manifest_sha256=sha(ROOT/'MANIFEST.json')))
        write(job/'STAGE.json',dict(phase='complete',attempt=attempt,state='SUCCEEDED'))
    except BaseException as error:
        write(job/'FAILURE.json',dict(phase=phase,error=repr(error),traceback=traceback.format_exc(),attempt=attempt));raise

if __name__=='__main__':main(int(sys.argv[1]))
