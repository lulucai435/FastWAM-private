"""Evaluate assigned tasks across all three arms and resume from per-scene receipts."""
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'routes'))
from common import BAC as BASELINES, outdir, read, sha, write
PYTHON = ROOT.parents[1]/'.venv/bin/python'
ARMS = tuple(read(ROOT/'SHARDS.json'))  # scheduler shards
POLICIES = ('edge','random','anticipate')


def now():
    return datetime.now(timezone.utc).isoformat()


def run(shard):
    assert shard in ARMS
    tasks = read(ROOT/'SHARDS.json')[shard]
    folder = ROOT/'jobs'/shard
    stamp = uuid.uuid4().hex[:12]
    work = folder/'attempts'/stamp
    work.mkdir(parents=True)
    os.environ.update(SR_SHARD='gripper_'+shard, CUDA_VISIBLE_DEVICES='0')
    target = len(tasks)*3
    finished, errors = set(), {}
    def status(phase, **kw):
        write(folder/'WORKER_STATUS.json', dict(phase=phase,updated=now(),shard=shard,
              attempt=stamp, completed_task_arms=len(finished),target_task_arms=target,errors=errors,**kw))
    with (folder/'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        status('preflight')
        gpu = subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,memory.total,driver_version',
                                       '--format=csv,noheader'],text=True)
        assert len(gpu.splitlines()) == 1 and 'H100' in gpu, gpu
        (work/'gpu.csv').write_text(gpu)
        subprocess.run([str(PYTHON),'-c','import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'],check=True)
        for visit in (1,2):
            for i,task in enumerate(tasks):
                order = POLICIES if (i+int(shard[1:]))%2==0 else ('anticipate','edge','random')
                for arm in order:
                    key = task+'/'+arm
                    if key in finished or (arm == 'random' and task+'/edge' not in finished):
                        continue
                    log=work/f'{task}_{arm}_{visit}.log'
                    status('evaluating',task=task,arm=arm,log=str(log))
                    with log.open('xb') as stream:
                        rc=subprocess.run(['bash',str(ROOT/'routes/run_task.sh'),arm,task,stamp+f'_{visit}'],
                                          stdout=stream,stderr=subprocess.STDOUT).returncode
                    if rc:
                        errors[key]=rc
                        continue
                    from summary import summarize_task
                    summarize_task(task,arm)
                    finished.add(key)
                    errors.pop(key,None)
        status('complete' if len(finished)==target else 'partial')
        return int(len(finished)!=target)


if __name__=='__main__':
    sys.exit(run(sys.argv[1]))
