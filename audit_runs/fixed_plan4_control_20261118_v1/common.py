"""Fixed fourth-plan control on the six completed stage-pilot scenes."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'action_residual_acs_20261019_v1'
SMOKE=ROOT.parent/'next_wam_20261022_v1'
PARENT=ROOT.parent/'skill_stage_budget_20261117_v1'


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
    return h.hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('w') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n');f.flush();os.fsync(f.fileno())
    temp.replace(path)


@lru_cache(None)
def protocol():return read(ROOT/'PROTOCOL.json')


@lru_cache(None)
def cases(task):return read(ROOT/'CASES.json')['tasks'][task]


def case(task,index):return cases(task)[index]
def scene_id(index):return index
def canonical_scene_id(index):return case(os.environ['SR_TASK'],index)['scene_id']
def pair_path(task,index):return ROOT/'pairs'/task/f"{case(task,index)['scene_id']:04d}.json"


def episode_path(task,method,index):
    assert method=='search'
    return ROOT/'runs'/task/method/'episodes'/f'{index:04d}.json'


def canonical_pair(task,index):
    path=pair_path(task,index);c=case(task,index)
    assert path.exists(),'This control must reuse an existing canonical scene'
    assert sha(path)==c['pair_sha256']
    p=read(path);assert p['task']==task and p['scene_seed']==c['scene_seed']
    return p


@lru_cache(None)
def masks():return {a['calls']:a for a in read(ROOT/'SCHEDULES.json')['arms']}


def source_record(task,index,arm):
    assert index%3=={'fixed97':0,'acquire_once':1}[arm]
    scene=index//3;c=case(task,scene)
    field='source_control' if arm=='fixed97' else 'source_acquire'
    source=c[field];path=Path(source['path'])
    assert sha(path)==source['sha256']
    r=read(path)
    assert r['manifest_sha256']==sha(PARENT/'MANIFEST.json')
    assert r['task']==task and r['episode_id']==index and r['case']['arm']==arm
    assert r['canonical_scene_id']==scene and r['pair_sha256']==c['pair_sha256']
    assert len(r['plans'])==r['replans'] and r['plans']
    return r


def load_control_episode(task,index):return source_record(task,index,'fixed97')
def load_acquire_episode(task,index):return source_record(task,index,'acquire_once')


def metadata(method):
    assert method=='search'
    return dict(method=method,schedules_sha256=sha(ROOT/'SCHEDULES.json'),
        retrospective_search=False,controller='fixed_fourth_plan_once',
        decision_input='plan_index_only; current state recorded for diagnostics, not budget selection',
        selection='All6 completed original stage-pilot scenes; no new admission or outcome selection',
        study_scope='Follow-up control after seeing pilot results; not a new holdout validation cohort',
        source_manifest_sha256=sha(PARENT/'MANIFEST.json'))


def load_episode(task,method,index):
    path=episode_path(task,method,index)
    if not path.exists():return None
    r=read(path);c=case(task,index)
    assert r['manifest_sha256']==sha(ROOT/'MANIFEST.json')
    assert (r['task'],r['episode_id'],r['case'])==(task,index,c)
    assert r['pair_sha256']==sha(pair_path(task,index))==c['pair_sha256']
    assert sha(r['video_path'])==r['video_sha256']
    assert r['replans']==len(r['plans'])>0
    for i,p in enumerate(r['plans']):
        assert p['planning_index']==i and p['budget']==(165 if i==3 else 97)
        assert p['layer_calls']==p['budget'] and p['shadow_extra_layer_calls']==0
        assert p['mask_sha256']==masks()[p['budget']]['mask_sha256']
        assert sha(p['inputs_path'])==p['inputs_sha256']
    for path,digest in r['runtime_files'].items():assert sha(path)==digest
    for path,digest in {p['warmup_gate_path']:p['warmup_gate_sha256'] for p in r['plans']}.items():
        assert sha(path)==digest and read(path)['passed']
    return r


def verify():
    for path,digest in read(ROOT/'MANIFEST.json')['files'].items():assert sha(path)==digest,path
    print('MANIFEST_VERIFIED',flush=True)
