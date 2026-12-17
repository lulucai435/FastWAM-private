import hashlib,json,os
from functools import lru_cache
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'action_residual_acs_20261019_v1'
SMOKE=ROOT.parent/'next_wam_20261022_v1'
PARENT=ROOT.parent/'corrected_budget_sr_sco_20261109_v1'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
 return h.hexdigest()
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
 with tmp.open('w') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 tmp.replace(p)
@lru_cache(None)
def protocol():return read(ROOT/'PROTOCOL.json')
def cases(task):
 rows=read(ROOT/'CASES.json')['tasks'][task]
 assert [r['case_id'] for r in rows]==list(range(len(rows)))
 return rows
def case(task,index):return cases(task)[index]
def selected_cases(task,phase):return [r for r in cases(task) if r['phase']==phase and r['execution']=='new']
def pair_path(task,index):return Path(case(task,index)['pair_path'])
def episode_path(task,method,index):return ROOT/'runs'/task/method/'episodes'/f'{index:04d}.json'
def canonical_pair(task,index):
 c=case(task,index);p=pair_path(task,index);assert sha(p)==c['pair_sha256']==c['source_pair']['sha256']
 row=read(p);assert (row['episode_id'],row['scene_seed'])==(c['source_canonical_scene_id'],c['scene_seed'])
 assert row['manifest_sha256']==c['source_pair_manifest_sha256'];return row
@lru_cache(None)
def masks():return {a['calls']:a for a in read(ROOT/'SCHEDULES.json')['arms']}
def budget_for(c,i):
 assert i>=0
 return 97 if c['kind']=='fixed' else (165 if c['start']<=i<c['start']+c['width'] else 97)
def metadata(method):return dict(method=method,schedules_sha256=sha(ROOT/'SCHEDULES.json'),retrospective_search=True,controller='predeclared_similarity_onset_window',selection_sha256=sha(ROOT/'SELECTION.json'))
@lru_cache(None)
def _source(path,digest):
 assert sha(path)==digest;row=read(path);assert not row['success']
 assert row['method']=='terminal_plain_b97_cg' and all(p['layer_calls']==97 for p in row['plans'])
 return row
def source_control(c):
 src=c['source_control'];row=_source(src['path'],src['sha256'])
 assert row['pair_sha256']==c['pair_sha256'];return row
def load_episode(task,method,index):
 c=case(task,index)
 if c['execution']=='reused':return load_reused(c)
 p=episode_path(task,method,index)
 if not p.exists():return None
 r=read(p)
 assert r['case']==c and r['manifest_sha256']==sha(ROOT/'MANIFEST.json')
 assert r['pair_sha256']==c['pair_sha256'] and len(r['plans'])==r['replans']>0
 assert sha(r['video_path'])==r['video_sha256']
 for i,v in enumerate(r['plans']):
  b=budget_for(c,i);assert v['planning_index']==i and v['budget']==v['layer_calls']==b
  assert v['shadow_extra_layer_calls']==0 and v['mask_sha256']==masks()[b]['mask_sha256']
  assert sha(v['inputs_path'])==v['inputs_sha256']
  assert v['prefix_matches_control97'] or c['kind']=='window' and i>=c['start']
 assert r['total_layer_calls']==sum(v['budget'] for v in r['plans'])
 for f,h in r['runtime_files'].items():assert sha(f)==h
 for f,h in {v['warmup_gate_path']:v['warmup_gate_sha256'] for v in r['plans']}.items():assert sha(f)==h and read(f)['passed']
 return r
def verify():
 for p,h in read(ROOT/'MANIFEST.json')['files'].items():assert sha(p)==h,p
 print('MANIFEST_VERIFIED',flush=True)

@lru_cache(None)
def _external(path,digest):
 assert sha(path)==digest
 r=read(path)
 assert r['manifest_sha256']==sha(Path(path).parents[4]/'MANIFEST.json')
 assert sha(r['video_path'])==r['video_sha256'] and sha(r['pair_path'])==r['pair_sha256']
 for p in r['plans']:
  assert sha(p['inputs_path'])==p['inputs_sha256']
 for path,digest in r['runtime_files'].items():assert sha(path)==digest
 return r
def load_baseline(c):
 s=c['source_baseline'];r=_external(s['path'],s['sha256'])
 assert not r['success'] and r['pair_sha256']==c['pair_sha256'] and r['canonical_scene_id']==c['scene_id']
 assert all(p['budget']==p['layer_calls']==97 for p in r['plans'])
 return r
def load_reused(c):
 s=c['source_intervention'];r=_external(s['path'],s['sha256']);baseline=load_baseline(c)
 assert r['pair_sha256']==c['pair_sha256'] and r['canonical_scene_id']==c['scene_id']
 assert (r['case']['start'],r['case']['width'])==(c['start'],c['width'])
 for i,p in enumerate(r['plans']):
  b=budget_for(c,i)
  assert p['budget']==p['layer_calls']==b and p['shadow_extra_layer_calls']==0
  assert p['mask_sha256']==masks()[b]['mask_sha256']
  if i<=c['start']:assert p['input_sha256']==baseline['plans'][i]['input_sha256']
  if i<c['start']:assert p['action_sha256']==baseline['plans'][i]['action_sha256']
 return r
