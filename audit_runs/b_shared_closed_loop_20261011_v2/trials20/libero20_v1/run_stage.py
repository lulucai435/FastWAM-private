"""SCO-only deferred LIBERO continuation. One writer per stage/method."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from launch_config import BASE,ROOT,OUTPUT,SOURCE,METHODS,tasks,identities,command
sys.path[:0]=[str(BASE/'common'),str(BASE/'recovery_v1'),str(OUTPUT/'reporting'),str(OUTPUT/'resume_artifacts_v1')]
from ab_runtime import atomic_json,file_hash
from recovery_revision import verify_recovery
from evidence import preflight_evidence,smoke_evidence,resume_evidence,valid_plan
from pair_evidence import canonical_pair_evidence
from traces import verify_tools,archive_unfinished,completed_trace

def verify():
    verify_tools()
    checks=json.loads((ROOT/'CHECKS_PASSED.json').read_text())
    assert checks['passed'] and checks['manifest_sha256']==file_hash(ROOT/'MANIFEST.json')
    assert checks['input_audit_sha256']==file_hash(ROOT/'INPUT_AUDIT.json')
    for name,h in json.loads((ROOT/'MANIFEST.json').read_text())['files'].items():
        assert file_hash(ROOT/name)==h,name
    revision=verify_recovery()
    manifest=json.loads((BASE/'EXECUTION_MANIFEST.json').read_text())
    for name,h in manifest['files'].items():assert file_hash(name)==h,name
    assets=manifest['assets']['libero']
    for key in ('checkpoint','prototype','stats'):assert file_hash(assets[key])==assets[key+'_sha'],key
    for stage in ('standard','libero90'):
        for row in rows(stage,'Full'):
            assert row['code_sha']==manifest['code_sha']
            if 'recovery_code_sha' in row:assert row['recovery_code_sha']==revision
    budget=json.loads((OUTPUT/'TRIAL_BUDGET.json').read_text())
    assert budget['episodes_per_task_condition']==20 and budget['episode_ids']==list(range(20))
    assert preflight_evidence(BASE/'runs/smoke/libero/preflight/PREFLIGHT_PASSED.json','libero',manifest)
    assert smoke_evidence(BASE,'libero',manifest) and resume_evidence(BASE,'libero',manifest)
    compatibility=json.loads((BASE/'runs/smoke/libero/LIBERO_COMPATIBILITY.json').read_text())
    assert {s:v['tasks'] for s,v in compatibility.items()}=={**{s:10 for s in ('libero_spatial','libero_object','libero_goal','libero_10')},'libero_90':90}
    for suite in compatibility.values():
        for asset in suite['assets']:assert file_hash(asset['path'])==asset['sha256'],asset['path']
    return manifest,revision

def rows(stage,method):
    return [json.loads(p.read_text()) for p in (OUTPUT/'runs'/stage/'libero'/method).rglob('*.json')
            if p.stem.isdigit() and p.parent.name=='standard']

def ready(stage):
    pair_root=OUTPUT/'pairs'/stage/'libero'
    return all((pair_root/s/str(t)/f'{e:04d}.{kind}.json').exists()
               for s,t,e in identities(stage) for kind in ('rng','obs'))

def run(stage,method,attempt):
    manifest,revision=verify()
    if method!='Full':
        while not ready(stage):
            print(f'WAITING_CANONICAL libero/{stage}/{method}',flush=True);time.sleep(30)
    os.environ['AB_PAIR_ROOT']=str(OUTPUT/'pairs'/stage)
    scope=OUTPUT/'runs'/stage/'libero'/method
    for p in scope.rglob('*.json'):
        if p.stem.isdigit() and p.parent.name=='standard':completed_trace(p)
    assert attempt and all(c.isalnum() or c in '_-' for c in attempt)
    archive_unfinished(scope,ROOT/'attempts'/attempt/'unfinished_trace_archive')
    cmd=command(sys.executable,manifest['assets']['libero'],stage,method)
    print('Launching',cmd,flush=True);subprocess.run(cmd,cwd=SOURCE,check=True)
    records=rows(stage,method)
    expected=identities(stage)
    assert len(records)==len(expected)
    assert {(r['suite'],int(r['task_id']),r['episode_id']) for r in records}==expected
    for row in records:
        assert row['method']==method and row['code_sha']==manifest['code_sha']
        if 'recovery_code_sha' in row:assert row['recovery_code_sha']==revision
        assert row['num_replans']==len(row['runtime'])>0
        assert all(valid_plan(p,method) for p in row['runtime'])
        assert canonical_pair_evidence(OUTPUT,stage,row)['verified']
    for p in scope.rglob('*.json'):
        if p.stem.isdigit() and p.parent.name=='standard':completed_trace(p)
    atomic_json(OUTPUT/'runs'/stage/'libero'/method/'METHOD_COMPLETE.json',{
        'method':method,'episodes':len(expected),'code_sha':manifest['code_sha'],
        'recovery_code_sha':revision,'launch_manifest_sha256':file_hash(ROOT/'MANIFEST.json')})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['standard','libero90'])
    parser.add_argument('method',choices=list(METHODS));parser.add_argument('attempt')
    args=parser.parse_args();run(args.stage,args.method,args.attempt)
