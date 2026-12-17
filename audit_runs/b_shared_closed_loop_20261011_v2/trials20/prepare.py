"""SCO-only adoption of fixed-index prefixes; preserve every original artifact."""
import hashlib,json,shutil
from pathlib import Path
BASE=Path('/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2')
ROOT=BASE/'trials20'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def copy_verified(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():shutil.copy2(source,target)
    assert sha(source)==sha(target),(source,target)

def link(name):
    p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():p.symlink_to(BASE/name)
    assert p.resolve()==(BASE/name).resolve()

for name,h in json.loads((ROOT/'ORCHESTRATION_MANIFEST.json').read_text())['files'].items():
    assert sha(ROOT/name)==h,name

for name in ['EXECUTION_MANIFEST.json','PROTOTYPE_MANIFEST.json','robotwin_source','libero_source',
             'common','recovery_v1','runs/smoke','pairs/smoke','verification',
             'RESUME_VERIFIED_libero.json','RESUME_VERIFIED_robotwin.json']:
    link(name)
manifest=json.loads((BASE/'EXECUTION_MANIFEST.json').read_text())
budget=json.loads((ROOT/'TRIAL_BUDGET.json').read_text())
assert budget['episode_ids']==list(range(20))
counts={'libero':0,'robotwin':0};adopted=[];preserved_extra={'libero':0,'robotwin':0}
for stage in ['standard','libero90']:
    for src in (BASE/'runs'/stage).rglob('*.json'):
        if not src.stem.isdigit() or src.parent.name not in ('standard','demo_clean','demo_randomized') or 'episodes' not in src.parts:continue
        row=json.loads(src.read_text());bench=row['benchmark']
        if row['episode_id']>=20:
            preserved_extra[bench]+=1
            continue
        assert row['code_sha']==manifest['code_sha'] and row['protocol_sha']==manifest['protocol_sha']
        assert row['checkpoint_sha']==manifest['assets'][bench]['checkpoint_sha']
        assert row['prototype_sha']==manifest['assets'][bench]['prototype_sha']
        plans=src.with_suffix('.plans.jsonl')
        copy_verified(plans,ROOT/plans.relative_to(BASE))
        copy_verified(src,ROOT/src.relative_to(BASE))
        counts[bench]+=1
        adopted.append({'source':str(src),'destination':str(ROOT/src.relative_to(BASE)),
                        'sha256':sha(src),'episode_id':row['episode_id'],'benchmark':bench})
    for src in (BASE/'pairs'/stage).rglob('*.json'):
        copy_verified(src,ROOT/src.relative_to(BASE))
record={'selection':'episode_id in 0..19, independent of success','episodes_reused':counts,
        'extra_historical_episodes_preserved_in_original_root':preserved_extra,'files':adopted}
(ROOT/'ADOPTION_MANIFEST.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({k:v for k,v in record.items() if k!='files'}),flush=True)
