"""Resume three terminal interrupted workers, without changing sealed experiment code."""
import json
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
RECOVERY=HERE.parent
sys.path.insert(0,str(RECOVERY))
from run_common import ROOT,read,write,sha,verify,load_episode,METHODS
from submit import call,listing,SCO

def main():
    verify()
    parents={0:'pt-t5d4nvqd',2:'pt-rntk720y',3:'pt-e4f8jrky'}
    protocol=read(ROOT/'PROTOCOL.json');adopt={}
    for shard in parents:
        for task in protocol['tasks'][shard::4]:
            for method in METHODS:
                for i in range(protocol['episodes_per_task_method']):
                    row=load_episode(task,method,i)
                    if row:adopt[f'{task}/{method}/{i}']=row['success']
    write(HERE/'ADOPTION.json',dict(episodes=len(adopt),outcomes=adopt,recovery_manifest_sha256=sha(RECOVERY/'MANIFEST.json')))
    print('VERIFIED_RESUME_EPISODES',len(adopt),flush=True)
    for shard,parent in parents.items():
        out=HERE/'jobs'/str(shard);out.mkdir(parents=True,exist_ok=True)
        assert not (out/'CREATE_ATTEMPT.json').exists(),'Already attempted; reconcile, do not duplicate'
        p=read(RECOVERY/'jobs'/str(shard)/'plan.json')
        p.update(name=f'fastwam-global-rollout-s{shard}-20261026-a2',parent_job=parent)
        write(out/'plan.json',p)
        old=json.loads(call(['acp','jobs','describe',parent,'--workspace-name',p['workspace']]))
        assert old['state']=='FAILED'
        lookup=['acp','jobs','list','--workspace-name',p['workspace'],'--display-name',p['name'],'-o','json']
        assert not listing(call(lookup)),'Matching attempt exists'
        args=['acp','jobs','create','--workspace-name',p['workspace'],'--aec2-name',p['pool'],
            '--job-name',p['name'],'--container-image-url',p['image'],'--training-framework','pytorch',
            '--worker-spec',p['spec'],'--worker-nodes','1','--priority','NORMAL','--quota-type','spot',
            '--enable-fault-tolerance=false','--retry-times','0','--storage-mount',p['mounts'],
            '--env','NVIDIA_DRIVER_CAPABILITIES:all','--command',p['command']]
        write(out/'CREATE_ATTEMPT.json',dict(args=args,submit_script_sha256=sha(__file__)))
        r=subprocess.run([SCO,'--profile','loop',*args],capture_output=True,text=True,timeout=90)
        (out/'create_response.txt').write_text(r.stdout+'\n'+r.stderr)
        assert r.returncode==0,'Reconcile create response before any retry'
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

if __name__=='__main__':main()
