"""Independent branch records; immutable teacher scenes and inputs remain read-only."""
import hashlib,json,os
from functools import lru_cache
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/'world_action_temporal_20261110_v1'
BASE=ROOT.parent/'action_residual_acs_20261019_v1'
SMOKE=ROOT.parent/'next_wam_20261022_v1'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(p)
def protocol():return read(ROOT/'PROTOCOL.json')
@lru_cache(maxsize=1)
def cohort():return read(ROOT/'COHORT.json')
def case(task,index):return cohort()['cases'][task][index]
def scene_id(index):return index
def environment_scene_id(index):return case(os.environ['SR_TASK'],index)['scene_id']
def pair_path(task,index):return Path(case(task,index)['pair_path'])
def canonical_pair(task,index):
    c=case(task,index);path=pair_path(task,index);assert sha(path)==c['pair_sha256']
    pair=read(path);assert pair['manifest_sha256']==protocol()['source_manifest_sha256']
    return pair
def masks():return {a['calls']:a for a in read(ROOT/'SCHEDULES.json')['arms']}
def bundle():return {}
def metadata(method):
    assert method in protocol()['methods']
    return dict(method=method,continuation_budget=97,cohort_sha256=sha(ROOT/'COHORT.json'),schedules_sha256=sha(ROOT/'SCHEDULES.json'))
def budget_for(method,index,branch_index):
    assert method in ('current165_then97','current97_then97')
    if index<branch_index:return 165
    if index>branch_index:return 97
    return 165 if method=='current165_then97' else 97
def episode_path(task,method,index):return ROOT/'runs'/task/method/'episodes'/f'{index:04d}.json'
def data_folder(task,index):return ROOT/'data'/task/f'{index:04d}'
def split(index):return 'development_control_fork'
@lru_cache(maxsize=12)
def teacher(task,index):
    c=case(task,index);p=Path(c['teacher_episode_path']);assert sha(p)==c['teacher_episode_sha256'];return read(p)
def load_episode(task,method,index):
    p=episode_path(task,method,index)
    if not p.exists():return None
    e=read(p);c=case(task,index)
    assert e['manifest_sha256']==sha(ROOT/'MANIFEST.json')
    assert (e['task'],e['method'],e['episode_id'])==(task,method,index)
    for k,v in metadata(method).items():assert e[k]==v
    assert e['replans']==len(e['plans'])>c['plan_index'] and type(e['success']) is bool
    assert e['pair_sha256']==sha(pair_path(task,index)) and sha(e['video_path'])==e['video_sha256']
    assert sha(e['fork_path'])==e['fork_sha256']
    f=read(e['fork_path']);assert f['case']==c and f['branch_reached']
    assert sha(f['actions_path'])==f['actions_sha256']
    assert f['prebranch_plan_checks']==c['plan_index']+1
    for p,digest in e['runtime_files'].items():assert sha(p)==digest
    for i,p in enumerate(e['plans']):
        b=budget_for(method,i,c['plan_index'])
        assert p['planning_index']==i and p['budget']==p['layer_calls']==b
        assert p['prefix_calls']==33 and p['suffix_calls']==b-33 and p['mask_sha256']==masks()[b]['mask_sha256']
        if i<c['plan_index'] or (method=='current165_then97' and i==c['plan_index']):assert p['action_sha256']==teacher(task,index)['plans'][i]['action_sha256']
    for p,d in {x['warmup_gate_path']:x['warmup_gate_sha256'] for x in e['plans']}.items():assert sha(p)==d and read(p)['passed']
    old=read(Path(protocol()['paired_continuation165_root'])/'runs'/task/'control165'/'forks'/f'{index:04d}.json')
    assert f['branch_snapshot_sha256']==old['branch_snapshot_sha256']
    assert f['continuation_budget']==97
    if method=='current97_then97':
        high=load_episode(task,'current165_then97',index);assert high is not None
        assert f['branch_snapshot_sha256']==read(high['fork_path'])['branch_snapshot_sha256']
    return e
def verify():
    for p,d in read(ROOT/'MANIFEST.json')['files'].items():assert sha(p)==d,p
    print('MANIFEST_VERIFIED',flush=True)

# Compatibility for the frozen parent feature module; no fitting is performed.
read_episode=load_episode
