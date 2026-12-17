"""SCO-only adoption; original episode artifacts remain immutable."""
import hashlib,json,shutil
from protocol import BASE,OLD,ROOT,excluded,excluded_pair
import sys
sys.path.insert(0,str(OLD/'reporting'))
from evidence import valid_plan
from pair_evidence import canonical_pair_evidence

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def copy(src,dst):
 dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():shutil.copy2(src,dst)
 assert sha(src)==sha(dst),(src,dst)
manifest=json.loads((BASE/'EXECUTION_MANIFEST.json').read_text())
for name,h in json.loads((ROOT/'MANIFEST.json').read_text())['files'].items():assert sha(ROOT/name)==h,name
adopted=[];excluded_rows=[]
for method in ['Full','B_shared_50','B_shared_25']:
 for p in (OLD/'runs/standard/robotwin'/method).rglob('*.json'):
  if not p.stem.isdigit() or p.parent.name not in ('demo_clean','demo_randomized'):continue
  row=json.loads(p.read_text());task=row['task_id'];condition=row['condition'];episode=row['episode_id']
  assert row['method']==method and 0<=episode<20
  if excluded(method,task,condition,episode):
   excluded_rows.append({'file':str(p),'reason':'affected_randomized_scene' if excluded_pair(task,condition) else 'duplicate_trace'});continue
  assert row['code_sha']==manifest['code_sha'] and row['protocol_sha']==manifest['protocol_sha']
  for key in ['checkpoint_sha','prototype_sha']:assert row[key]==manifest['assets']['robotwin'][key]
  assert row['num_replans']==len(row['runtime'])>0 and all(valid_plan(x,method) for x in row['runtime'])
  assert canonical_pair_evidence(OLD,'standard',row)['verified'],p
  trace=p.with_suffix('.plans.jsonl');lines=[json.loads(s) for s in trace.read_text().splitlines()]
  assert len(lines)==len(row['runtime']) and all(all(r.get(k)==v for k,v in t.items()) for t,r in zip(lines,row['runtime'])),p
  video=__import__('pathlib').Path(row['video_path']);assert video.is_file() and video.stat().st_size>32
  copy(p,ROOT/p.relative_to(OLD));copy(trace,ROOT/trace.relative_to(OLD))
  adopted.append({'file':str(p),'sha256':sha(p),'method':method})
for p in (OLD/'pairs/standard/robotwin').rglob('*.json'):
 rel=p.relative_to(OLD/'pairs/standard/robotwin');task,condition=rel.parts[:2]
 if excluded_pair(task,condition):continue
 if p.parent.name!='admission_rng' and (not p.stem.isdigit() or int(p.stem)>=20):continue
 copy(p,ROOT/p.relative_to(OLD))
for name in ['EXECUTION_MANIFEST.json','PROTOTYPE_MANIFEST.json','libero_source','robotwin_source','recovery_v1','common','verification','RESUME_VERIFIED_libero.json','RESUME_VERIFIED_robotwin.json','runs/smoke','pairs/smoke']:
 p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists():p.symlink_to(BASE/name)
 assert p.resolve()==(BASE/name).resolve()
# Preserve deferred LIBERO data in the report root as-is; no LIBERO GPU work here.
for name in ['runs/standard/libero','runs/libero90','pairs/standard/libero','pairs/libero90']:
 source=OLD/name
 if source.exists():
  p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True)
  if not p.exists():p.symlink_to(source)
copy(OLD/'TRIAL_BUDGET.json',ROOT/'TRIAL_BUDGET.json')
result={'adopted':adopted,'excluded':excluded_rows,'counts':{m:sum(x['method']==m for x in adopted) for m in ['Full','B_shared_50','B_shared_25']},'source_manifest_sha256':sha(ROOT/'MANIFEST.json')}
(ROOT/'ADOPTION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='adopted'}))
