"""Submit exactly one finite one-GPU eager diagnostic job and persist verified identity."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
JOBS = ROOT/'jobs'
JOBS.mkdir(exist_ok=True)
BASELINE = ROOT.parent.parent/'acs50_joint_20261129_v1/jobs/bac75'
CLI = '/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco'
NAME = 'fastwam-bac-causal-1129'
def read(p): return json.loads(p.read_text())
def write(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    tmp.replace(p)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def cli(*args):
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    return subprocess.check_output([CLI,'--profile','loop','acp','jobs',*args],env=env,text=True,timeout=100).strip()
def matching(space):
    result=cli('list','--workspace-name',space,'--display-name',NAME,'-o','json')
    return [] if result=='No jobs found' else [r for r in json.loads(result) if r['display_name']==NAME]
def submit():
    base=read(BASELINE/'CREATE_ATTEMPT.json')
    space=base['workspace']
    found=matching(space)
    if not found:
        assert '--status' not in sys.argv and not (JOBS/'CREATE_ATTEMPT.json').exists()
        assert '--storage-mount' in cli('create','--help')
        args=base['command']
        src=[ROOT/n for n in ('experiment.py','worker.sh','PROTOCOL.json','submit.py')]
        seal=JOBS/'CODE.sha256'
        seal.write_text(''.join(f'{sha(p)}  {p}\n' for p in src))
        startup=shlex.join(['bash','-c',f'echo "{sha(seal)}  {seal}" | sha256sum --quiet -c - && sha256sum --quiet -c {seal} && exec timeout --signal=TERM --kill-after=60s 7200 bash {ROOT}/worker.sh'])
        args[args.index('--job-name')+1]=NAME
        args[args.index('--command')+1]=startup
        write(JOBS/'CREATE_ATTEMPT.json',dict(name=NAME,workspace=space,profile='loop',command=args,seal_sha256=sha(seal),states=48))
        (JOBS/'CREATE_RESPONSE.txt').write_text(cli(*args)+'\n')
        for _ in range(10):
            found=matching(space)
            if found: break
            time.sleep(2)
    assert len(found)==1 and (JOBS/'CREATE_ATTEMPT.json').is_file()
    job=json.loads(cli('describe',found[0]['name'],'--workspace-name',space,'-o','json'))
    plan=read(JOBS/'CREATE_ATTEMPT.json')['command']
    prev=read(BASELINE/'job_verified.json')
    role,=job['roles']
    assert role['total_replicas']==1 and role['resource_spec'][0]['requests']['nvidia.com/gpu']=='1'
    assert role['resource_spec'][0]['name']==prev['roles'][0]['resource_spec'][0]['name'] and role['image_path']==prev['roles'][0]['image_path']
    assert role['startup_script']==plan[plan.index('--command')+1] and job['display_name']==NAME
    assert job['resource_pool']['name']==prev['resource_pool']['name'] and job['scheduling']['quota_type']=='SPOT'
    mounts=lambda j:{(m['id'],m['subdir'],m['mount_path']) for m in j['mount']}
    assert mounts(job)==mounts(prev)
    write(JOBS/'job_verified.json',job)
    status=dict(name=job['name'],display_name=NAME,state=job['state'],workspace=space,gpus=1,heldout_states=48,observed_epoch=time.time())
    write(JOBS/'STATUS.json',status)
    print(json.dumps(status))
if __name__=='__main__':
    with (JOBS/'submission.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        submit()
