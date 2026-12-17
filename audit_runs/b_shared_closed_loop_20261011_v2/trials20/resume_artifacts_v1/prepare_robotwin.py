"""Pre-launch artifact hygiene for one disjoint scene-fixed RoboTwin shard."""
import argparse,json
from pathlib import Path
from traces import verify_tools,sha,archive_unfinished,completed_trace

ROOT=Path(__file__).resolve().parent
SCENE=ROOT.parent/'scene_fixed_v3'

def prepare(method,shard,attempt):
    verify_tools()
    assert attempt and all(c.isalnum() or c in '_-' for c in attempt)
    gate=json.loads((SCENE/'SCENE_SMOKE_PASSED.json').read_text())
    assert gate['passed'] and gate['real_episodes']==6 and gate['manifest_sha256']==sha(SCENE/'MANIFEST.json')
    import yaml
    tasks=list(yaml.safe_load((SCENE/'robotwin_root/task_config/_eval_step_limit.yml').read_text()))
    assert len(tasks)==len(set(tasks))==50
    archive=ROOT/'attempts'/attempt
    archive.mkdir(parents=True,exist_ok=False)
    records=[];orphans=[]
    for task in tasks[shard::2]:
        scope=SCENE/'runs/standard/robotwin'/method/task
        for p in scope.rglob('*.json'):
            if p.stem.isdigit() and p.parent.name in ('demo_clean','demo_randomized'):
                records.append(completed_trace(p,known={}))
        orphans.extend(archive_unfinished(scope,archive/task))
    result={'method':method,'shard':shard,'tasks':tasks[shard::2],
            'completed_records_checked':len(records),'orphan_traces_archived':len(orphans),
            'records':records,'resume_tools_sha256':sha(ROOT/'MANIFEST.json')}
    (archive/'PREPARED.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='records'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('method',choices=['Full','B_shared_50','B_shared_25'])
    p.add_argument('shard',type=int,choices=[0,1]);p.add_argument('attempt');a=p.parse_args()
    prepare(a.method,a.shard,a.attempt)
