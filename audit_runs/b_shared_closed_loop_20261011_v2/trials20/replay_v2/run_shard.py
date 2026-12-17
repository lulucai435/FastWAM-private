"""Statically disjoint B_shared task shards; no cross-node flock dependency."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from ab_runtime import ROOT as BASE,atomic_json,file_hash
ROOT=BASE/'trials20';HERE=ROOT/'replay_v2'
sys.path.insert(0,str(ROOT/'parallel_v1'))
from schedule import ready,command

def run(method,attempt,shard):
    assert method in ('B_shared_50','B_shared_25') and shard in (0,1)
    checked=json.loads((HERE/'CHECKS_PASSED.json').read_text());assert checked['passed']
    revision=file_hash(HERE/'MANIFEST.json');assert checked['manifest_sha256']==revision
    for name,sha in json.loads((HERE/'MANIFEST.json').read_text())['files'].items():assert file_hash(HERE/name)==sha,name
    for name,target in json.loads((HERE/'MANIFEST.json').read_text())['symlinks'].items():assert str((HERE/name).resolve())==target,name
    prepared=json.loads((ROOT/'PREPARATION_PASSED.json').read_text());assert prepared['passed']
    for name,key in [('TRIAL_BUDGET.json','trial_budget_sha256'),('ADOPTION_MANIFEST.json','adoption_sha256'),('ORCHESTRATION_MANIFEST.json','execution_manifest_sha256')]:assert file_hash(ROOT/name)==prepared[key]
    for name,sha in json.loads((ROOT/'ORCHESTRATION_MANIFEST.json').read_text())['files'].items():assert file_hash(ROOT/name)==sha,name
    for name,sha in json.loads((ROOT/'parallel_v1/MANIFEST.json').read_text())['files'].items():assert file_hash(ROOT/'parallel_v1'/name)==sha,name
    manifest=json.loads((BASE/'EXECUTION_MANIFEST.json').read_text());assets=manifest['assets']['robotwin']
    for path,sha in manifest['files'].items():assert file_hash(path)==sha,path
    for name in ('checkpoint','stats','prototype'):assert file_hash(assets[name])==assets[name+'_sha'],name
    sys.path.insert(0,str(ROOT/'reporting'))
    from evidence import preflight_evidence,smoke_evidence,resume_evidence
    assert preflight_evidence(BASE/'runs/smoke/robotwin/preflight/PREFLIGHT_PASSED.json','robotwin',manifest)
    assert smoke_evidence(BASE,'robotwin',manifest) and resume_evidence(BASE,'robotwin',manifest)
    import yaml
    source=BASE/'robotwin_source'
    tasks=list(yaml.safe_load((source/'third_party/RoboTwin/task_config/_eval_step_limit.yml').read_text()));assert len(tasks)==50
    tasks=tasks[shard::2];assert len(tasks)==25
    output=ROOT/'runs/standard/robotwin'/method;output.mkdir(parents=True,exist_ok=True)
    pair_root=ROOT/'pairs/standard';os.environ['AB_PAIR_ROOT']=str(pair_root)
    atomic_json(ROOT/'attempts'/attempt/'SHARD.json',{'method':method,'shard':shard,'tasks':tasks,'replay_patch_sha':revision})
    for task in tasks:
        while not ready(pair_root,task):
            print(f'WAITING_CANONICAL {method} shard={shard} task={task}',flush=True);time.sleep(30)
        for condition in ('demo_clean','demo_randomized'):
            cmd=command(sys.executable,source,assets,output,method,task)
            cmd[1]=str(source/'experiments/robotwin/eval_robotwin_single.py')
            cmd=[x for x in cmd if not x.startswith(('MULTIRUN.','EVALUATION.robotwin_root='))]
            cmd += [f'EVALUATION.robotwin_root={HERE}/robotwin_root',f'EVALUATION.task_config={condition}','gpu_id=0']
            print('Launching',cmd,flush=True);subprocess.run(cmd,cwd=source,check=True)
    records=[json.loads(p.read_text()) for p in output.rglob('*.json') if p.stem.isdigit() and p.parent.name in ('demo_clean','demo_randomized')]
    rows=[r for r in records if r['task_id'] in tasks]
    assert len(rows)==1000
    assert {(r['task_id'],r['condition'],r['episode_id']) for r in rows}=={(t,c,e) for t in tasks for c in ('demo_clean','demo_randomized') for e in range(20)}
    assert all(r['method']==method and r['replay_patch_sha']==revision for r in rows)
    atomic_json(output/f'SHARD_{shard}_COMPLETE.json',{'method':method,'shard':shard,'episodes':1000,'replay_patch_sha':revision})
    if len(records)==2000:
        atomic_json(output/'METHOD_COMPLETE.json',{'method':method,'episodes':2000,'code_sha':manifest['code_sha']})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('method',choices=['B_shared_50','B_shared_25']);p.add_argument('attempt');p.add_argument('shard',type=int,choices=[0,1]);a=p.parse_args();run(a.method,a.attempt,a.shard)
