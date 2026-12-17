"""Scene-fixed native rollout; finite smoke gate and disjoint full-scope shards."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from protocol import BASE,OLD,ROOT,METHODS,AFFECTED,CONDITIONS,partitions
from ab_runtime import atomic_json,file_hash
sys.path.insert(0,str(OLD/'reporting'))
from evidence import preflight_evidence,smoke_evidence,resume_evidence,valid_plan
from pair_evidence import canonical_pair_evidence

def verify():
    prepared=json.loads((ROOT/'PREPARED.json').read_text());assert prepared['passed']
    assert prepared['manifest_sha256']==file_hash(ROOT/'MANIFEST.json')
    assert prepared['adoption_sha256']==file_hash(ROOT/'ADOPTION.json')
    m=json.loads((ROOT/'MANIFEST.json').read_text())
    for name,h in m['files'].items():assert file_hash(ROOT/name)==h,name
    for name,target in m['symlinks'].items():assert str((ROOT/name).resolve())==target,name
    base=json.loads((BASE/'EXECUTION_MANIFEST.json').read_text());assets=base['assets']['robotwin']
    for name,h in base['files'].items():assert file_hash(name)==h,name
    for key in ['checkpoint','stats','prototype']:assert file_hash(assets[key])==assets[key+'_sha'],key
    assert preflight_evidence(BASE/'runs/smoke/robotwin/preflight/PREFLIGHT_PASSED.json','robotwin',base)
    assert smoke_evidence(BASE,'robotwin',base) and resume_evidence(BASE,'robotwin',base)
    return base

def invoke(manifest,stage,method,task,condition,n):
    source=BASE/'robotwin_source';assets=manifest['assets']['robotwin'];out=ROOT/'runs'/stage/'robotwin'/method
    out.mkdir(parents=True,exist_ok=True);os.environ['AB_PAIR_ROOT']=str(ROOT/'pairs'/stage)
    keep=METHODS[method]
    cmd=[sys.executable,str(source/'experiments/robotwin/eval_robotwin_single.py'),
      'task=robotwin_uncond_3cam_384_release_1e-4',f'ckpt={assets["checkpoint"]}',
      f'EVALUATION.dataset_stats_path={assets["stats"]}',f'EVALUATION.ab_prototype_path={assets["prototype"]}',
      'seed=42','gpu_id=0','EVALUATION.action_horizon=32','EVALUATION.num_inference_steps=10','EVALUATION.sigma_shift=5.0',
      'EVALUATION.compile_action_infer=false','EVALUATION.replan_steps=24','EVALUATION.instruction_type=unseen',
      f'EVALUATION.robotwin_root={ROOT}/robotwin_root',f'EVALUATION.output_dir={out}',
      f'EVALUATION.eval_num_episodes={n}',f'EVALUATION.task_name={task}',f'EVALUATION.task_config={condition}',
      f'EVALUATION.ab_mode={"full" if keep is None else "B_shared"}',f'EVALUATION.ab_keep={"null" if keep is None else keep}']
    print('Launching',cmd,flush=True);subprocess.run(cmd,cwd=source,check=True)

def rows(stage,method):
    return [json.loads(p.read_text()) for p in (ROOT/'runs'/stage/'robotwin'/method).rglob('*.json') if p.stem.isdigit() and p.parent.name in CONDITIONS]

def smoke(m):
    # Real reset/replay gate for both tasks sharing the nonzero-bias bug, all methods.
    for task in sorted(AFFECTED):
        for method in METHODS:invoke(m,'fix_smoke',method,task,'demo_randomized',1)
    collected=[];revision=file_hash(ROOT/'MANIFEST.json')
    for method in METHODS:
        records=rows('fix_smoke',method)
        assert len(records)==2 and {r['task_id'] for r in records}==AFFECTED
        for r in records:
            assert r['scene_fix_sha']==revision and r['episode_id']==0 and r['num_replans']>0
            assert all(valid_plan(x,method) for x in r['runtime'])
            assert canonical_pair_evidence(ROOT,'fix_smoke',r)['verified']
            collected.append({k:r[k] for k in ['task_id','method','condition','success','initial_state_or_scene_seed','scene_fix_sha']})
    atomic_json(ROOT/'SCENE_SMOKE_PASSED.json',{'passed':True,'manifest_sha256':revision,'real_episodes':6,'records':collected})

def ready(task,condition):
    return all((ROOT/'pairs/standard/robotwin'/task/condition/f'{i:04d}.json').exists() for i in range(20))

def formal(m,method,shard):
    gate=json.loads((ROOT/'SCENE_SMOKE_PASSED.json').read_text());assert gate['passed'] and gate['real_episodes']==6 and gate['manifest_sha256']==file_hash(ROOT/'MANIFEST.json')
    import yaml
    tasks=list(yaml.safe_load((ROOT/'robotwin_root/task_config/_eval_step_limit.yml').read_text()));todo=partitions(tasks,shard)
    atomic_json(ROOT/'runs/standard/robotwin/TASK_LIST.json',tasks)
    for task in todo:
        for condition in CONDITIONS:
            if method!='Full':
                while not ready(task,condition):print(f'WAITING_CANONICAL {method} shard={shard} task={task}/{condition}',flush=True);time.sleep(30)
            invoke(m,'standard',method,task,condition,20)
    records=[r for r in rows('standard',method) if r['task_id'] in todo]
    assert len(records)==1000
    assert {(r['task_id'],r['condition'],r['episode_id']) for r in records}=={(t,c,e) for t in todo for c in CONDITIONS for e in range(20)}
    for r in records:assert r['method']==method and r['code_sha']==m['code_sha'] and canonical_pair_evidence(ROOT,'standard',r)['verified']
    out=ROOT/'runs/standard/robotwin'/method
    atomic_json(out/f'SHARD_{shard}_COMPLETE.json',{'method':method,'shard':shard,'episodes':1000,'scene_fix_sha':file_hash(ROOT/'MANIFEST.json')})
    if all((out/f'SHARD_{s}_COMPLETE.json').exists() for s in [0,1]):
        atomic_json(out/'METHOD_COMPLETE.json',{'method':method,'episodes':2000,'code_sha':m['code_sha']})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['smoke','formal']);p.add_argument('method',choices=list(METHODS));p.add_argument('shard',type=int,choices=[0,1]);a=p.parse_args();m=verify()
    smoke(m) if a.stage=='smoke' else formal(m,a.method,a.shard)
