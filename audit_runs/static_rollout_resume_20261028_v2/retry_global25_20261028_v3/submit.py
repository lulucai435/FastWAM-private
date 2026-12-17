"""Verify shared sources once; reconcile exact names and validate each new allocation."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SCO='/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco'
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def call(args):
    for attempt in range(3):
        try:
            p=subprocess.run([SCO,'--profile','loop',*args],capture_output=True,text=True,timeout=90)
            assert p.returncode==0,p.stderr[-2000:]
            return p.stdout
        except (AssertionError,subprocess.TimeoutExpired):
            if args[:3]==['acp','jobs','create'] or attempt==2:raise
            print('Retrying read-only SCO query',attempt+1,flush=True)
def listing(raw):return [] if raw.strip()=='No jobs found' else json.loads(raw)
def verify():
    manifest=read(ROOT/'MANIFEST.json');pins=dict(manifest['files'])
    for p in manifest['dependency_manifests']:
        for file,h in read(Path(p))['files'].items():
            assert file not in pins or pins[file]==h,file;pins[file]=h
    for p,h in pins.items():assert sha(p)==h,p
    print('VERIFIED',len(pins),'deduplicated files',flush=True)
def submit(name):
    out=ROOT/'jobs'/name;p=read(out/'plan.json')
    parent=json.loads(call(['acp','jobs','describe',p['parent_job'],'--workspace-name',p['workspace']]))
    assert parent['state']=='FAILED','Never overlap an active parent'
    if name=='global25':
        dependency=json.loads(call(['acp','jobs','describe','pt-573ysaoo','--workspace-name',p['workspace']]))
        assert dependency['state']=='FAILED','Original scene producer must be terminal'
    assert not (out/'CREATE_ATTEMPT.json').exists(),'Reconcile previous create first'
    lookup=['acp','jobs','list','--workspace-name',p['workspace'],'--display-name',p['name'],'-o','json']
    assert not listing(call(lookup)),'Exact-name attempt already exists'
    args=['acp','jobs','create','--workspace-name',p['workspace'],'--aec2-name',p['pool'],
        '--job-name',p['name'],'--container-image-url',p['image'],'--training-framework','pytorch',
        '--worker-spec',p['spec'],'--worker-nodes','1','--priority','NORMAL','--quota-type','spot',
        '--enable-fault-tolerance=false','--retry-times','0','--storage-mount',p['mounts'],
        '--env','NVIDIA_DRIVER_CAPABILITIES:all','--command',p['command']]
    write(out/'CREATE_ATTEMPT.json',dict(args=args))
    raw=call(args);(out/'create_response.txt').write_text(raw)
    jobs=listing(call(lookup));assert len(jobs)==1
    write(out/'submission.json',jobs[0]);jid=jobs[0]['name']
    j=json.loads(call(['acp','jobs','describe',jid,'--workspace-name',p['workspace']]))
    role=j['roles'][0];spec=role['resource_spec'][0]
    assert role['total_replicas']==1 and spec['name']==p['spec']
    assert role['startup_script']==p['command'] and role['image_path']==p['image']
    assert {k:spec['requests'][k] for k in ('cpu','memory','nvidia.com/gpu')}=={'cpu':'8','memory':'128','nvidia.com/gpu':'1'}
    assert j['resource_pool']['name']==p['pool'] and j['scheduling']['quota_type']=='SPOT'
    assert j['fault_tolerance']['backoff_limit']==0 and j['lme']['max_retries']==0
    assert {(m['mount_path'],m['subdir'],m['type'],m['id']) for m in j['mount']}=={
        ('/data','/L202500128','PV_AFS','01995896-d54c-7816-90b3-0ce73bce9936'),
        ('/share','/share-folder','PV_AFS','01995896-d54c-7816-90b3-0ce73bce9936')}
    write(out/'job_verified.json',j)
    print(json.dumps(dict(run=name,job=jid,state=j['state'],verified=True)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--only',choices=['global25']);a=p.parse_args();verify()
    for name in ([a.only] if a.only else ['global25']):submit(name)
