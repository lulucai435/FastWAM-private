"""Freeze the workers and create or reconcile the four single-GPU SCO shards."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

from worker import ACS, BAC, DYNAMIC, ROOT, TOTAL_SHARDS, write

TEMPLATE = ROOT.parent/'cross_task_dynamic_sr_20261125_v1/jobs/s0'
sys.path.insert(0, str(ROOT.parent/'full_bac50_sr_20261125_v1'))
from sco_submit import cli


def read(path):
    return json.loads(path.read_text())


def freeze(scope):
    target = ROOT/'jobs'/scope
    sources = [ACS]
    if scope in ('static', 'both'):
        sources += [BAC]
    if scope in ('dynamic', 'both'):
        sources += [DYNAMIC]
    paths = [ROOT/'worker.py']
    for src in sources:
        spec = read(src/'PROTOCOL.json')
        assert len(set(spec['tasks'])) == 50 and spec['scenes_per_task'] == 10, src
        assert (src/'MANIFEST.json').is_file(), src
        paths += [p for p in src.iterdir() if p.is_file() and p.suffix in ('.py','.sh','.json')]
    checksum = ''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n' for p in sorted(set(paths)))
    target.mkdir(parents=True, exist_ok=True)
    code = target/'CODE.sha256'
    if code.exists():
        assert code.read_text() == checksum, 'Sealed worker or protocol changed'
    else:
        code.write_text(checksum)
    return code


def run(scope, shard, status_only):
    out = ROOT/'jobs'/scope/f's{shard}'
    out.mkdir(parents=True,exist_ok=True)
    sample = read(TEMPLATE/'plan.json')
    space = sample['workspace']
    name = f'fastwam-50x10-{scope}-s{shard}-20261126'
    def lookup():
        output = cli('list','--workspace-name',space,'--display-name',name,'-o','json').strip()
        return [] if output == 'No jobs found' else [j for j in json.loads(output) if j['display_name']==name]
    with (out/'submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        found = lookup()
        marker = out/'CREATE_ATTEMPT.json'
        if not status_only and not found:
            assert not marker.exists(), 'Prior create needs reconciliation'
            code = ROOT/'jobs'/scope/'CODE.sha256'
            assert code.is_file(), 'Run --freeze first'
            h = hashlib.sha256(code.read_bytes()).hexdigest()
            cmd = f'sha256sum --quiet -c {shlex.quote(str(code))} && exec /data/code/FastWAM/.venv/bin/python -B -u {shlex.quote(str(ROOT/"worker.py"))} {scope} {shard}'
            startup = 'bash -c ' + shlex.quote(cmd)
            args = ['create','--workspace-name',space,'--aec2-name',sample['pool'],'--job-name',name,
                    '--container-image-url',sample['image'],'--training-framework','pytorch',
                    '--worker-spec',sample['spec'],'--worker-nodes','1','--priority','NORMAL',
                    '--quota-type','spot','--enable-fault-tolerance=true','--retry-times','2',
                    '--storage-mount',sample['mounts'],'--env','NVIDIA_DRIVER_CAPABILITIES:all','--command',startup]
            write(marker,dict(name=name,scope=scope,shard=shard,source_digest=h,startup=startup,command=args))
            response = cli(*args)
            (out/'create_response.txt').write_text(response)
            for _ in range(12):
                found = lookup()
                if found:
                    break
                time.sleep(2)
        if len(found)!=1 or not marker.exists():
            raise RuntimeError(f'Unable to identify submitted job {name}. Matches {len(found)}')
        j = json.loads(cli('describe',found[0]['name'],'--workspace-name',space,'-o','json'))
        role, = j['roles']
        spec, = role['resource_spec']
        assert role['total_replicas']==1 and spec['requests']['nvidia.com/gpu']=='1' and spec['name']==sample['spec']
        assert role['startup_script']==read(marker)['startup'] and role['image_path']==sample['image']
        assert j['resource_pool']['name']==sample['pool'] and j['scheduling']['quota_type']=='SPOT'
        expected_mounts = read(TEMPLATE/'job_verified.json')['mount']
        fields=('id','subdir','mount_path','zone')
        assert {tuple(m[k] for k in fields) for m in expected_mounts}=={tuple(m[k] for k in fields) for m in j['mount']}
        write(out/'job_verified.json', j)
        rec = dict(job=j['name'], state=j['state'], name=name, scope=scope, shard=shard,
                   tasks=read(ACS/'PROTOCOL.json')['tasks'][shard::TOTAL_SHARDS], gpu_count=1,
                   observed=dt.datetime.now().astimezone().isoformat(timespec='seconds'))
        write(out/'STATUS.json',rec)
        print(j['name'],j['state'],name,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('scope',choices=('static','both','dynamic'))
    p.add_argument('--shard',type=int,choices=range(TOTAL_SHARDS))
    p.add_argument('--freeze',action='store_true')
    p.add_argument('--status',action='store_true')
    a=p.parse_args()
    if a.freeze:
        print(freeze(a.scope))
    elif a.shard is not None:
        run(a.scope,a.shard,a.status)
    else:
        p.error('Specify --shard or --freeze')
