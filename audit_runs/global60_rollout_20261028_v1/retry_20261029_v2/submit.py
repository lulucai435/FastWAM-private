"""Exact-name reconciliation and verified resource/mount settings."""
import argparse
import json
import subprocess
from retry_common import ROOT,read,write,verify
SCO='/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco'
def call(args):
    for attempt in range(3):
        try:
            r=subprocess.run([SCO,'--profile','loop',*args],capture_output=True,text=True,timeout=90)
            if r.returncode:raise RuntimeError(r.stderr[-1500:])
            return r.stdout
        except (RuntimeError,subprocess.TimeoutExpired):
            if attempt==2:raise
            print('Retrying read-only query',attempt+1,flush=True)
def listing(raw):return [] if raw.strip()=='No jobs found' else json.loads(raw)
def main(shard):
    out=ROOT/'jobs'/str(shard);p=read(out/'plan.json')
    assert not (out/'CREATE_ATTEMPT.json').exists(),'Reconcile previous create attempt first'
    parent=json.loads(call(['acp','jobs','describe',p['parent_job'],'--workspace-name',p['workspace']]))
    assert parent['state']=='FAILED','Never overlap active parent'
    if shard==3:
        producer=json.loads(call(['acp','jobs','describe','pt-5f8957fo','--workspace-name',p['workspace']]))
        assert producer['state']=='FAILED','Never overlap active producer'
    lookup=['acp','jobs','list','--workspace-name',p['workspace'],'--display-name',p['name'],'-o','json']
    assert not listing(call(lookup)),'Exact job name already exists'
    args=['acp','jobs','create','--workspace-name',p['workspace'],'--aec2-name',p['pool'],
        '--job-name',p['name'],'--container-image-url',p['image'],'--training-framework','pytorch',
        '--worker-spec',p['spec'],'--worker-nodes','1','--priority','NORMAL','--quota-type','spot',
        '--enable-fault-tolerance=false','--retry-times','0','--storage-mount',p['mounts'],
        '--env','NVIDIA_DRIVER_CAPABILITIES:all','--command',p['command']]
    write(out/'CREATE_ATTEMPT.json',dict(args=args))
    r=subprocess.run([SCO,'--profile','loop',*args],capture_output=True,text=True,timeout=90)
    (out/'create_response.txt').write_text(r.stdout+'\n'+r.stderr)
    assert r.returncode==0,'Inspect create response; do not blindly retry'
    jobs=listing(call(lookup));assert len(jobs)==1
    write(out/'submission.json',jobs[0]);jid=jobs[0]['name']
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
    write(out/'job_verified.json',j)
    print(json.dumps(dict(shard=shard,job=jid,state=j['state'],verified=True)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,choices=(2,3));a=p.parse_args()
    verify()
    for shard in ([a.shard] if a.shard is not None else (2,3)):main(shard)
