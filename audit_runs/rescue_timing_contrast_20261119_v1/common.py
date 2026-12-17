"""Frozen source identities and resumable within-scene timing contrasts."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'action_residual_acs_20261019_v1'
SMOKE=ROOT.parent/'next_wam_20261022_v1'

def read(path): return json.loads(Path(path).read_text())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with tmp.open('w') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n');stream.flush();os.fsync(stream.fileno())
    tmp.replace(path)
@lru_cache(None)
def protocol():return read(ROOT/'PROTOCOL.json')
@lru_cache(None)
def cases(task):return read(ROOT/'CASES.json')['tasks'][task]
def case(task,index):return cases(task)[index]
def scene_id(index):return index
def canonical_scene_id(index):return case(os.environ['SR_TASK'],index)['scene_id']
def pair_path(task,index):return Path(case(task,index)['pair_path'])
def episode_path(task,method,index):
    assert method=='search'
    return ROOT/'runs'/task/method/'episodes'/f'{index:04d}.json'
def canonical_pair(task,index):
    spec=case(task,index);path=pair_path(task,index)
    assert sha(path)==spec['pair_sha256']==spec['source_pair']['sha256']
    value=read(path)
    assert value['manifest_sha256']==spec['source_manifest_sha256']
    assert (value['task'],value['episode_id'],value['scene_seed'])==(task,spec['source_canonical_scene_id'],spec['scene_seed'])
    return value
@lru_cache(None)
def masks():return {a['calls']:a for a in read(ROOT/'SCHEDULES.json')['arms']}
def budget_for(spec,index):
    assert type(index)is int and index>=0
    assert spec['kind']=='window' and spec['arm']=='window165'
    assert type(spec['start'])is int and spec['start']>=0
    assert type(spec['width'])is int and spec['width'] in (1,2,4)
    return 165 if spec['start']<=index<spec['start']+spec['width'] else 97
def metadata(method):
    assert method=='search'
    return dict(method=method,schedules_sha256=sha(ROOT/'SCHEDULES.json'),retrospective_search=True,
        controller='predeclared_plan_window',decision_input='predeclared_window_and_plan_index_only',
        selection='Five previously exposed development scenes; complete p2..p8 single-upgrade grid',
        interpretation='Within-scene timing-label discovery; not an automatic signal policy or new-scene SR test')
@lru_cache(None)
def _read_source(path,digest):
    assert sha(path)==digest
    r=read(path); source_root=Path(path).parents[4]
    assert r['manifest_sha256']==sha(source_root/'MANIFEST.json')
    assert sha(r['video_path'])==r['video_sha256']
    assert sha(r['pair_path'])==r['pair_sha256']
    assert r['replans']==len(r['plans'])>0
    assert r['total_layer_calls']==sum(p['layer_calls'] for p in r['plans'])
    for i,p in enumerate(r['plans']):
        assert p['planning_index']==i and p['budget']==p['layer_calls']
        assert sha(p['inputs_path'])==p['inputs_sha256']
        assert p['mask_sha256']==masks()[p['budget']]['mask_sha256']
        payload=json.dumps(p['stage_observation'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        assert hashlib.sha256(payload).hexdigest()==p['stage_observation_sha256']
    for p,h in r['runtime_files'].items():assert sha(p)==h
    for p,h in {p['warmup_gate_path']:p['warmup_gate_sha256'] for p in r['plans']}.items():
        assert sha(p)==h and read(p)['passed']
    return r

def source_for_spec(spec,which='source_control'):
    assert which in ('source_control','source_intervention')
    source=spec[which];r=_read_source(source['path'],source['sha256'])
    assert (r['task'],r['canonical_scene_id'],r['scene_seed'])==(spec['task'],spec['source_canonical_scene_id'],spec['scene_seed'])
    assert r['manifest_sha256']==spec['source_manifest_sha256']
    assert r['pair_sha256']==spec['pair_sha256']
    if which=='source_control':
        assert r['episode_id']==spec['control_index']
        assert all(p['budget']==p['layer_calls']==97 for p in r['plans'])
    else:
        assert r['episode_id']==spec['source_intervention_case_id']
        assert [i for i,p in enumerate(r['plans']) if p['budget']==165]==[spec['start']]
        baseline=source_for_spec(spec)
        validate_prefix(r,baseline,spec['start'])
    return r

def load_source_episode(task,index,which='source_control'):
    assert which=='source_control','No full165 baseline is required or assumed'
    return source_for_spec(case(task,index),which)
def load_control_episode(task,index):return load_source_episode(task,index)
def validate_prefix(record,baseline,start):
    for i,p in enumerate(record['plans'][:start+1]):
        assert i<len(baseline['plans'])
        q=baseline['plans'][i]
        for key in ('input_sha256','stage_observation_sha256'):
            assert p[key]==q[key],(i,key)
        if i<start:assert p['action_sha256']==q['action_sha256'] and p['budget']==97

def load_episode(task,method,index):
    path=episode_path(task,method,index)
    if not path.exists():return None
    r=read(path);spec=case(task,index)
    assert r['manifest_sha256']==sha(ROOT/'MANIFEST.json')
    assert (r['task'],r['episode_id'],r['case'])==(task,index,spec)
    assert r['canonical_scene_id']==spec['scene_id']
    assert r['source_canonical_scene_id']==spec['source_canonical_scene_id']
    assert r['scene_seed']==spec['scene_seed']
    assert r['pair_sha256']==spec['pair_sha256']==sha(pair_path(task,index))
    assert sha(r['video_path'])==r['video_sha256']
    assert r['replans']==len(r['plans'])>0
    budgets=[p['budget'] for p in r['plans']]
    assert budgets==[budget_for(spec,i) for i in range(len(budgets))]
    assert r['total_layer_calls']==sum(p['layer_calls'] for p in r['plans'])==sum(budgets)
    assert r['high_plans']==budgets.count(165)
    assert r['executed_high_plan_indices0']==[i for i,b in enumerate(budgets) if b==165]
    assert r['incremental_calls_over97_same_length']==68*budgets.count(165)
    for i,p in enumerate(r['plans']):
        assert p['planning_index']==i and p['layer_calls']==p['budget'] and p['shadow_extra_layer_calls']==0
        assert p['mask_sha256']==masks()[p['budget']]['mask_sha256']
        assert sha(p['inputs_path'])==p['inputs_sha256']
        if i<=spec['start']:
            assert p['prefix_checked'] and p['prefix_matches_control97']
            if i<spec['start']:assert p['prefix_action_checked']
    validate_prefix(r,load_control_episode(task,index),spec['start'])
    for p,h in r['runtime_files'].items():assert sha(p)==h
    for p,h in {p['warmup_gate_path']:p['warmup_gate_sha256'] for p in r['plans']}.items():
        assert sha(p)==h and read(p)['passed']
    return r

def verify():
    for path,digest in read(ROOT/'MANIFEST.json')['files'].items():assert sha(path)==digest,path
    print('MANIFEST_VERIFIED',flush=True)
