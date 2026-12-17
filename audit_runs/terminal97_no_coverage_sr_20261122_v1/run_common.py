"""Fixed97 coverage ablation on the original120 canonical scenes."""
import hashlib,json,os
from functools import lru_cache
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'action_residual_acs_20261019_v1'
SMOKE=ROOT.parent/'next_wam_20261022_v1'
PARENT=ROOT.parent/'global_dynamic_rollout_20261026_v1'
SCHEDULE_SOURCE=ROOT/'SCHEDULES.json'
METHODS=('terminal97_no_coverage_cg',)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.{os.getpid()}.tmp')
 with t.open('w') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 t.replace(p)
def verify():
 for p,h in read(ROOT/'MANIFEST.json')['files'].items():assert sha(p)==h,p
 print('MANIFEST_VERIFIED',flush=True)
@lru_cache(None)
def baseline(task,index):
 row=next(r for r in read(ROOT/'COHORT.json')['rows'] if r['task']==task and r['scene_id']==index)
 assert sha(row['source97']['path'])==row['source97']['sha256']
 b=read(row['source97']['path'])
 assert b['success']==row['low97_success'] and b['method']=='terminal_plain_b97_cg'
 assert b['episode_id']==index and b['task']==task
 assert b['pair_sha256']==row['pair_sha256']
 assert all(p['layer_calls']==97 for p in b['plans'])
 return b
def pair_path(task,index):return PARENT/'pairs'/task/f'{index:04d}.json'
@lru_cache(None)
def canonical_pair(task,index):
 assert task in read(ROOT/'PROTOCOL.json')['tasks'] and 0<=index<10
 b=baseline(task,index);p=pair_path(task,index);assert sha(p)==b['pair_sha256']
 r=read(p);assert r['episode_id']==index and r['scene_seed']==b['scene_seed']
 assert r['manifest_sha256']==sha(PARENT/'MANIFEST.json')
 return r
def mask_hash(mask):return hashlib.sha256(bytes(int(x) for row in mask for x in row)).hexdigest()
@lru_cache(None)
def schedule_record(method):
 assert method in METHODS
 r=read(SCHEDULE_SOURCE)['arms'][0];m=r['mask']
 assert len(m)==10 and all(len(row)==30 and all(type(v) is bool for v in row) for row in m)
 assert not any(m[0]) and not any(m[-1]) and not any(m[1][:3])
 assert 300-sum(map(sum,m))==r['calls']==97
 assert r['calls_per_step']==[30-sum(row) for row in m]==[30,3,0,0,4,2,22,6,0,30]
 assert mask_hash(m)==r['mask_sha256']
 return r
def fixed_schedule(method):return schedule_record(method)['mask']
def schedule_metadata(method):
 r=schedule_record(method)
 return dict(method=method,arm=r['name'],budget=r['name'],layer_calls=97,mask_sha256=r['mask_sha256'],schedules_sha256=sha(SCHEDULE_SOURCE))
def episode_path(task,method,index):
 assert method in METHODS
 return ROOT/'runs'/task/method/'episodes'/f'{index:04d}.json'
def load_episode(task,method,index):
 p=episode_path(task,method,index)
 if not p.exists():return None
 r=read(p);ident=schedule_metadata(method)
 assert r['manifest_sha256']==sha(ROOT/'MANIFEST.json')
 assert r['parent_manifest_sha256']==sha(PARENT/'MANIFEST.json')
 assert (r['task'],r['method'],r['episode_id'])==(task,method,index)
 assert (r['H'],r['N'],r['replan_steps'])==(32,10,8)
 assert (r['condition'],r['instruction_type'])==('demo_clean','unseen')
 assert r['replans']==len(r['plans'])>0 and type(r['success']) is bool
 for k,v in ident.items():assert r[k]==v and all(q[k]==v for q in r['plans'])
 assert r['pair_sha256']==sha(pair_path(task,index)) and r['scene_seed']==canonical_pair(task,index)['scene_seed']
 assert sha(r['video_path'])==r['video_sha256']
 for f,h in r['runtime_files'].items():assert sha(f)==h
 for f,h in {q['warmup_gate_path']:q['warmup_gate_sha256'] for q in r['plans']}.items():
  assert sha(f)==h
  g=read(f);assert g['passed'] and g['mask_sha256']==ident['mask_sha256'] and g['actual_eager_calls']==97 and g['compiled_replay_exact']
 return r
