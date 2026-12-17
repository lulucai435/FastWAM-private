"""Submit/reconcile three finite weighted138 SR shards without duplicate jobs."""
import argparse
import json
import os
import subprocess
from run_common import ROOT, read, write, verify

SCO='/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco'


def call(args):
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    result=subprocess.run([SCO,'--profile','loop',*args],env=env,capture_output=True,text=True,timeout=60)
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:])
    return result.stdout


def matching(plan):
    text=call(['acp','jobs','list','--workspace-name',plan['workspace'],'--display-name',plan['name'],'-o','json'])
    return [] if text.strip()=='No jobs found' else [j for j in json.loads(text) if j['display_name']==plan['name']]


def inspect(shard, plan, job):
    value=json.loads(call(['acp','jobs','describe',job,'--workspace-name',plan['workspace']]))
    role=value['roles'][0];spec=role['resource_spec'][0]
    assert len(value['roles'])==1 and role['total_replicas']==1 and spec['name']==plan['spec']
    assert role['startup_script']==plan['command'] and role['image_path']==plan['image']
    assert spec['requests']['cpu']=='8' and spec['requests']['memory']=='128' and spec['requests']['nvidia.com/gpu']=='1'
    assert value['resource_pool']['name']==plan['pool'] and value['scheduling']['quota_type']=='SPOT'
    assert value['fault_tolerance']['backoff_limit']==0 and value['lme']['max_retries']==0
    template=read(ROOT/'jobs/RESOURCE_TEMPLATE.json')
    fields=('mount_path','subdir','type','id')
    assert {tuple(m[k] for k in fields) for m in value['mount']}=={tuple(m[k] for k in fields) for m in template['mount']}
    out=ROOT/'jobs'/str(shard)
    write(out/'job_verified.json',value)
    status=dict(shard=shard,job=job,state=value['state'],resource_verified=True,observed_update_time=value.get('update_time'))
    write(out/'STATUS.json',status)
    print(json.dumps(status),flush=True)
    return status


def main(shards,status_only):
    if not status_only:
        verify()
    observed={}
    for shard in shards:
        if not status_only and shard != 0:
            from gpu_preflight import check_complete
            check_complete()
        out=ROOT/'jobs'/str(shard);plan=read(out/'plan.json')
        jobs=matching(plan)
        if status_only:
            assert len(jobs)==1, (shard,'Expected exactly one job')
        else:
            assert not (out/'CREATE_ATTEMPT.json').exists(), 'Prior creation attempted; reconcile before retry'
            assert not jobs, 'Matching job already exists'
            args=['acp','jobs','create','--workspace-name',plan['workspace'],'--aec2-name',plan['pool'],
                  '--job-name',plan['name'],'--container-image-url',plan['image'],'--training-framework','pytorch',
                  '--worker-spec',plan['spec'],'--worker-nodes','1','--priority','NORMAL','--quota-type','spot',
                  '--enable-fault-tolerance=false','--retry-times','0','--storage-mount',plan['mounts'],
                  '--env','NVIDIA_DRIVER_CAPABILITIES:all','--command',plan['command']]
            write(out/'CREATE_ATTEMPT.json',dict(args=args))
            (out/'create_response.txt').write_text(call(args))
            jobs=matching(plan)
            assert len(jobs)==1, 'Reconcile exact name; do not duplicate'
            write(out/'submission.json',jobs[0])
        observed[str(shard)]=inspect(shard,plan,jobs[0]['name'])
    old=read(ROOT/'CURRENT_ATTEMPTS.json') if (ROOT/'CURRENT_ATTEMPTS.json').exists() else dict(jobs={})
    old['jobs'].update(observed)
    old['complete']=len(old['jobs'])==3 and all(j['state']=='SUCCEEDED' for j in old['jobs'].values())
    write(ROOT/'CURRENT_ATTEMPTS.json',old)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--shard',type=int,choices=range(3))
    parser.add_argument('--status',action='store_true')
    args=parser.parse_args()
    main([args.shard] if args.shard is not None else range(3),args.status)
