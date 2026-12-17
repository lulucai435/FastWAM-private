"""Two disjoint shared-data jobs; exact-name reconciliation prevents duplicates."""
import argparse
import json
import subprocess
from pathlib import Path
import importlib.util
ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent
spec=importlib.util.spec_from_file_location('frozen_experiment',PARENT/'experiment.py')
experiment=importlib.util.module_from_spec(spec);spec.loader.exec_module(experiment)
read,dump=experiment.read,experiment.dump
def verify():
    experiment.verify()
    for p,h in read(ROOT/'MANIFEST.json')['files'].items():assert experiment.sha(p)==h,p
    print('FROZEN_PARENT_AND_RETRY_VERIFIED',flush=True)

SCO='/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco'


def call(args):
    for attempt in range(3):
        try:
            r=subprocess.run([SCO,'--profile','loop',*args],capture_output=True,text=True,timeout=90)
            if r.returncode:raise RuntimeError(f'SCO {r.returncode}: {r.stderr[-1500:]}')
            return r.stdout
        except (RuntimeError,subprocess.TimeoutExpired):
            if attempt==2:raise
            print('Retrying read-only lookup',attempt+1,flush=True)


def listing(raw):return [] if raw.strip()=='No jobs found' else json.loads(raw)


def main(group):
    verify();out=ROOT/'jobs'/group;p=read(out/'plan.json')
    parent=json.loads(call(['acp','jobs','describe',p['parent_job'],'--workspace-name',p['workspace']]))
    assert parent['state']=='FAILED','Parent must be terminal before retry'
    assert not (out/'CREATE_ATTEMPT.json').exists(),'Creation attempted; reconcile exact job name'
    lookup=['acp','jobs','list','--workspace-name',p['workspace'],'--display-name',p['name'],'-o','json']
    assert not listing(call(lookup)),'Matching job already exists'
    args=['acp','jobs','create','--workspace-name',p['workspace'],'--aec2-name',p['pool'],
        '--job-name',p['name'],'--container-image-url',p['image'],'--training-framework','pytorch',
        '--worker-spec',p['spec'],'--worker-nodes','1','--priority','NORMAL','--quota-type','spot',
        '--enable-fault-tolerance=false','--retry-times','0','--storage-mount',p['mounts'],
        '--env','NVIDIA_DRIVER_CAPABILITIES:all','--command',p['command']]
    dump(out/'CREATE_ATTEMPT.json',dict(args=args))
    r=subprocess.run([SCO,'--profile','loop',*args],capture_output=True,text=True,timeout=90)
    (out/'create_response.txt').write_text(r.stdout+'\n'+r.stderr)
    assert r.returncode==0,'Inspect create response; do not blindly retry'
    jobs=listing(call(lookup));assert len(jobs)==1
    dump(out/'submission.json',jobs[0]);jid=jobs[0]['name']
    j=json.loads(call(['acp','jobs','describe',jid,'--workspace-name',p['workspace']]))
    role=j['roles'][0];spec=role['resource_spec'][0]
    assert role['total_replicas']==1 and spec['name']==p['spec']
    assert role['startup_script']==p['command'] and role['image_path']==p['image']
    assert spec['requests']['cpu']=='8' and spec['requests']['memory']=='128' and spec['requests']['nvidia.com/gpu']=='1'
    assert j['resource_pool']['name']==p['pool'] and j['scheduling']['quota_type']=='SPOT'
    assert j['fault_tolerance']['backoff_limit']==0 and j['lme']['max_retries']==0
    assert {(m['mount_path'],m['subdir'],m['type'],m['id']) for m in j['mount']}=={
        ('/data','/L202500128','PV_AFS','01995896-d54c-7816-90b3-0ce73bce9936'),
        ('/share','/share-folder','PV_AFS','01995896-d54c-7816-90b3-0ce73bce9936')}
    dump(out/'job_verified.json',j)
    print(json.dumps(dict(group=group,job=jid,state=j['state'],verified=True)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',choices=['sensitivity'],required=True)
    main(p.parse_args().group)
