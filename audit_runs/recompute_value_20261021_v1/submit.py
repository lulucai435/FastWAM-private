"""One authorized job; save create response before parsing or recovery."""
import hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SCO='/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco'


def call(args):
    r=subprocess.run([SCO,'--profile','loop',*args],capture_output=True,text=True,timeout=90)
    if r.returncode:raise RuntimeError(f'SCO exit {r.returncode}: {r.stderr[-1500:]}')
    return r.stdout


def parse_list(raw):
    # This SCO version emits this literal even with -o json when no jobs match.
    if raw.strip()=='No jobs found':return []
    value=json.loads(raw)
    if not isinstance(value,list):raise ValueError('Unexpected jobs-list schema')
    return value


def main():
    assert not (ROOT/'CREATE_ATTEMPT.json').exists(),'Create already attempted: recover by exact name, do not resubmit'
    for n,h in json.loads((ROOT/'manifest.json').read_text())['files'].items():
        assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h,n
    p=json.loads((ROOT/'submission_plan.json').read_text())
    lookup=['acp','jobs','list','--workspace-name',p['workspace'],'--display-name',p['name'],'-o','json']
    existing=parse_list(call(lookup));assert not existing,'Matching job exists'
    args=['acp','jobs','create','--workspace-name',p['workspace'],'--aec2-name',p['pool'],
        '--job-name',p['name'],'--container-image-url',p['image'],'--training-framework','pytorch',
        '--worker-spec',p['spec'],'--worker-nodes','1','--priority','NORMAL','--quota-type','spot',
        '--enable-fault-tolerance=false','--retry-times','0','--storage-mount',p['mounts'],
        '--env','NVIDIA_DRIVER_CAPABILITIES:all','--command',p['command']]
    (ROOT/'CREATE_ATTEMPT.json').write_text(json.dumps(dict(args=args),indent=2)+'\n')
    raw=call(args);(ROOT/'create_response.txt').write_text(raw)
    jobs=parse_list(call(lookup));assert len(jobs)==1,jobs
    jid=jobs[0]['name'];assert jobs[0]['display_name']==p['name']
    (ROOT/'submission.json').write_text(json.dumps(jobs[0],indent=2)+'\n')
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
    (ROOT/'job_verified.json').write_text(json.dumps(j,indent=2)+'\n')
    (ROOT/'STATE.md').write_text(f"Job **{jid}** submitted, configuration verified; platform **{j['state']}**. GPU gates and results pending.\n")
    print(json.dumps(dict(job_id=jid,state=j['state'],configuration_verified=True)))


if __name__=='__main__':main()
