"""Submit exactly one named authorized job; never retry create after ambiguity."""
import argparse
import json
import subprocess
from pathlib import Path
from experiment import ROOT,read,dump,verify

SCO='/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco'


def call(args):
    r=subprocess.run([SCO,'--profile','loop',*args],capture_output=True,text=True,timeout=90)
    if r.returncode:raise RuntimeError(f'SCO {r.returncode}: {r.stderr[-1500:]}')
    return r.stdout


def listing(raw):
    if raw.strip()=='No jobs found':return []
    x=json.loads(raw);assert isinstance(x,list);return x


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--kind',choices=['profile','reuse','predict'],required=True)
    kind=parser.parse_args().kind;verify();out=ROOT/'jobs'/kind
    assert not (out/'CREATE_ATTEMPT.json').exists(),'Creation already attempted; recover by exact display name'
    p=read(out/'plan.json')
    lookup=['acp','jobs','list','--workspace-name',p['workspace'],'--display-name',p['name'],'-o','json']
    assert not listing(call(lookup)),'Matching job already exists'
    args=['acp','jobs','create','--workspace-name',p['workspace'],'--aec2-name',p['pool'],
      '--job-name',p['name'],'--container-image-url',p['image'],'--training-framework','pytorch',
      '--worker-spec',p['spec'],'--worker-nodes','1','--priority','NORMAL','--quota-type','spot',
      '--enable-fault-tolerance=false','--retry-times','0','--storage-mount',p['mounts'],
      '--env','NVIDIA_DRIVER_CAPABILITIES:all','--command',p['command']]
    dump(out/'CREATE_ATTEMPT.json',dict(args=args))
    result=subprocess.run([SCO,'--profile','loop',*args],capture_output=True,text=True,timeout=90)
    (out/'create_response.txt').write_text(result.stdout+'\n'+result.stderr)
    assert result.returncode==0,'Create failed; inspect saved response, do not blindly resubmit'
    jobs=listing(call(lookup));assert len(jobs)==1 and jobs[0]['display_name']==p['name']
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
    (out/'STATE.md').write_text(f'Job {jid} submitted; platform {j["state"]}; configuration verified. GPU gates pending.\n')
    print(json.dumps(dict(kind=kind,job=jid,state=j['state'],verified=True)),flush=True)


if __name__=='__main__':main()
