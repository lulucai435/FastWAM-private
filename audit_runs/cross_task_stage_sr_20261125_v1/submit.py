"""Create exactly one authorized SCO replica, then verify resolved resources."""
import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from common import ROOT, read, write, verify, sha, protocol

SCO = '/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco'


def call(args):
    env = {k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    proc = subprocess.run([SCO,'--profile','loop',*args],env=env,capture_output=True,text=True,timeout=60)
    if proc.returncode:
        raise RuntimeError(f'SCO command failed ({proc.returncode}): {proc.stderr[-1800:]}')
    return proc.stdout


def matching(plan):
    output = call(['acp','jobs','list','--workspace-name',plan['workspace'],
                   '--display-name',plan['name'],'-o','json'])
    if output.strip() == 'No jobs found':
        return []
    return [j for j in json.loads(output) if j['display_name'] == plan['name']]


def inspect(plan,job_id,out):
    job = json.loads(call(['acp','jobs','describe',job_id,'--workspace-name',plan['workspace'],'-o','json']))
    role = job['roles'][0]
    assert len(job['roles']) == 1 and role['total_replicas'] == 1
    spec = role['resource_spec'][0]
    assert spec['name'] == plan['spec'] and spec['requests']['nvidia.com/gpu'] == '1'
    assert spec['requests']['cpu'] == '8' and spec['requests']['memory'] == '128'
    assert role['startup_script'] == plan['command'] and role['image_path'] == plan['image']
    assert job['resource_pool']['name'] == plan['pool'] and job['scheduling']['quota_type'] == 'SPOT'
    assert job['fault_tolerance']['backoff_limit'] == 0 and job['lme']['max_retries'] == 0
    assert {x['key']:x['value'] for x in job['env']}['NVIDIA_DRIVER_CAPABILITIES'] == 'all'
    fields = ('mount_path','subdir','type','id','zone')
    template = read(ROOT/'jobs/RESOURCE_TEMPLATE.json')
    assert {tuple(m[k] for k in fields) for m in job['mount']} == {tuple(m[k] for k in fields) for m in template['mount']}
    write(out/'job_verified.json',job)
    status = dict(job=job_id,state=job['state'],resource_verified=True,output_root=str(ROOT),
                  observed_utc=datetime.now(timezone.utc).isoformat(),manifest_sha256=sha(ROOT/'MANIFEST.json'))
    write(out/'STATUS.json',status)

    print(json.dumps(status),flush=True)


def main(shard,status_only,attempt):
    if attempt < 1:
        raise ValueError('Attempt must be at least 1')
    out = ROOT/'jobs'/shard
    plan = read(out/'plan.json')
    if attempt > 1:
        base_name = plan['name']
        for prior in range(1,attempt):
            previous_name = base_name if prior==1 else f'{base_name}-r{prior}'
            jobs = matching(dict(plan,name=previous_name))
            if len(jobs)!=1 or jobs[0]['state'] not in {'FAILED','SUSPENDED','STOPPED','TERMINATED','CANCELED','CANCELLED'}:
                raise ValueError(f'Prior attempt must have ended abnormally: {previous_name}')
        plan['name'] = f'{base_name}-r{attempt}'
        initial = ' sco_01'
        assert plan['command'].endswith(initial)
        plan['command'] = plan['command'][:-len(initial)] + f' sco_{attempt:02d}'
        out = out/f'sco_{attempt:02d}'/'submission'
        out.mkdir(parents=True,exist_ok=True)
    if not status_only:
        verify()
    jobs = matching(plan)
    if not status_only:
        assert not jobs, 'Matching job exists; use --status instead of creating again'
        attempted = out/'CREATE_ATTEMPT.json'
        assert not attempted.exists(), 'A create was already attempted; reconcile without resubmitting'
        help_text = call(['acp','jobs','create','--help'])
        assert all(k in help_text for k in ('--env','--storage-mount','--retry-times'))
        args = ['acp','jobs','create','--workspace-name',plan['workspace'],'--aec2-name',plan['pool'],
            '--job-name',plan['name'],'--container-image-url',plan['image'],'--training-framework','pytorch',
            '--worker-spec',plan['spec'],'--worker-nodes','1','--priority','NORMAL','--quota-type','spot',
            '--enable-fault-tolerance=false','--retry-times','0','--storage-mount',plan['mounts'],
            '--env','NVIDIA_DRIVER_CAPABILITIES:all','--command',plan['command']]
        with attempted.open('x') as stream:
            json.dump(dict(args=args,manifest_sha256=sha(ROOT/'MANIFEST.json')),stream,indent=2)
        (out/'create_response.txt').write_text(call(args))
        for _ in range(6):
            jobs = matching(plan)
            if jobs:
                break
            time.sleep(2)
    assert len(jobs) == 1, 'Cannot uniquely resolve the job; inspect without repeating create'
    write(out/'submission.json',jobs[0])
    inspect(plan,jobs[0]['name'],out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('shard',choices=protocol()['shards'])
    parser.add_argument('--status',action='store_true')
    parser.add_argument('--attempt',type=int,default=1)
    args = parser.parse_args()
    main(args.shard,args.status,args.attempt)
