"""Independent method worker; follow completed canonical Full scene groups."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from ab_runtime import ROOT as BASE,atomic_json,file_hash
from schedule import METHODS,ready,command
ROOT=BASE/'trials20'
HERE=ROOT/'parallel_v1'

def run(method,attempt):
    prepared=json.loads((ROOT/'PREPARATION_PASSED.json').read_text());assert prepared['passed']
    for name,key in [('TRIAL_BUDGET.json','trial_budget_sha256'),('ADOPTION_MANIFEST.json','adoption_sha256'),('ORCHESTRATION_MANIFEST.json','execution_manifest_sha256')]:
        assert file_hash(ROOT/name)==prepared[key],name
    for name,sha in json.loads((ROOT/'ORCHESTRATION_MANIFEST.json').read_text())['files'].items():assert file_hash(ROOT/name)==sha,name
    checked=json.loads((HERE/'CHECKS_PASSED.json').read_text());assert checked['passed']
    assert checked['manifest_sha256']==file_hash(HERE/'MANIFEST.json')
    for name,sha in json.loads((HERE/'MANIFEST.json').read_text())['files'].items():assert file_hash(HERE/name)==sha,name
    manifest=json.loads((BASE/'EXECUTION_MANIFEST.json').read_text());assets=manifest['assets']['robotwin']
    for path,sha in manifest['files'].items():assert file_hash(path)==sha,path
    for name in ['checkpoint','stats','prototype']:assert file_hash(assets[name])==assets[name+'_sha'],name
    sys.path.insert(0,str(ROOT/'reporting'))
    from evidence import preflight_evidence,smoke_evidence,resume_evidence
    assert preflight_evidence(BASE/'runs/smoke/robotwin/preflight/PREFLIGHT_PASSED.json','robotwin',manifest)
    assert smoke_evidence(BASE,'robotwin',manifest) and resume_evidence(BASE,'robotwin',manifest)
    import yaml
    source=BASE/'robotwin_source';tasks=list(yaml.safe_load((source/'third_party/RoboTwin/task_config/_eval_step_limit.yml').read_text()))
    assert len(tasks)==50
    output=ROOT/'runs/standard/robotwin';atomic_json(output/'TASK_LIST.json',tasks)
    method_out=output/method;method_out.mkdir(parents=True,exist_ok=True)
    pair_root=ROOT/'pairs/standard';os.environ['AB_PAIR_ROOT']=str(pair_root)
    for task in tasks:
        if method!='Full':
            while not ready(pair_root,task):
                print(f'WAITING_CANONICAL method={method} task={task}: Full scene IDs 0..19 for both conditions',flush=True)
                time.sleep(30)
        cmd=command(sys.executable,source,assets,method_out,method,task)
        print('Launching',cmd,flush=True);subprocess.run(cmd,cwd=source,check=True)
        # Native manager reports describe its single task; retain each invocation separately.
        report_dir=ROOT/'attempts'/attempt/'task_reports'/task;report_dir.mkdir(parents=True,exist_ok=True)
        import shutil
        for name in ['summary.json','summary.csv','failed_tasks.txt']:
            p=method_out/name
            if p.exists():shutil.copy2(p,report_dir/name)
    rows=[json.loads(p.read_text()) for p in method_out.rglob('*.json') if p.stem.isdigit() and p.parent.name in ('demo_clean','demo_randomized')]
    assert len(rows)==2000
    assert {(r['task_id'],r['condition'],r['episode_id']) for r in rows}=={(t,c,e) for t in tasks for c in ('demo_clean','demo_randomized') for e in range(20)}
    assert all(r['method']==method and r['code_sha']==manifest['code_sha'] for r in rows)
    atomic_json(method_out/'METHOD_COMPLETE.json',{'method':method,'episodes':2000,'code_sha':manifest['code_sha']})
    if all((output/m/'METHOD_COMPLETE.json').exists() for m in METHODS):
        atomic_json(output/'STAGE_COMPLETE.json',{'stage':'standard','benchmark':'robotwin','episodes_per_method':2000,'code_sha':manifest['code_sha'],'methods':list(METHODS)})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('method',choices=list(METHODS));parser.add_argument('attempt')
    args=parser.parse_args();run(args.method,args.attempt)
