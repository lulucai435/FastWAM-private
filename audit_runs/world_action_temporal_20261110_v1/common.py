"""Immutable inputs, phase-separated scenes and atomic episode receipts."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

ROOT=Path(__file__).resolve().parent
AUDITS=ROOT.parent
BASE=AUDITS/'action_residual_acs_20261019_v1'
SMOKE=AUDITS/'next_wam_20261022_v1'
PARENT=AUDITS/'world_action_dynamic_20261110_v1'
METHODS=('temporal','simple','random','fixed97','fixed138','fixed165')

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.{os.getpid()}.tmp')
    with t.open('w') as f:
        json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    t.replace(p)
def protocol():return read(ROOT/'PROTOCOL.json')
def scene_id(index):return protocol()['phase_scene_ids'][os.environ['TEMPORAL_PHASE']][index]
def split(scene):
    return next(k for k,ids in protocol()['split_scene_ids'].items() if scene in ids)
def pair_path(task,scene):return ROOT/'pairs'/task/f'{scene:04d}.json'
def masks():return {a['calls']:a for a in read(ROOT/'SCHEDULES.json')['arms']}
def episode_path(task,method,scene):return ROOT/'runs'/task/method/'episodes'/f'{scene:04d}.json'
def data_folder(task,scene):return ROOT/'data'/task/f'{scene:04d}'

def canonical_pair(task,index):
    scene=scene_id(index);p=pair_path(task,scene)
    if not p.exists():
        assert os.environ['TEMPORAL_PHASE']=='admit'
        return None
    row=read(p);assert row['manifest_sha256']==sha(ROOT/'MANIFEST.json')
    frozen=ROOT/'SCENES_COMPLETE.json'
    if frozen.exists():assert sha(p)==read(frozen)['files'][str(p)]
    return row

@lru_cache(maxsize=1)
def bundle():
    receipt=read(ROOT/'deployment/COMPLETE.json')
    assert receipt['manifest_sha256']==sha(ROOT/'MANIFEST.json')
    assert sha(ROOT/'deployment/FIT.json')==receipt['fit_sha256']
    return read(ROOT/'deployment/FIT.json')

def metadata(method):
    value=dict(method=method,schedules_sha256=sha(ROOT/'SCHEDULES.json'))
    if method not in ('teacher','admit'):
        bundle();value['controller_sha256']=sha(ROOT/'deployment/FIT.json')
    return value

def read_episode(task,method,scene):
    p=episode_path(task,method,scene)
    if not p.exists():return None
    r=read(p)
    assert (r['task'],r['method'],r['episode_id'])==(task,method,scene)
    assert r['manifest_sha256']==sha(ROOT/'MANIFEST.json')
    for key,value in metadata(method).items():assert r[key]==value
    assert r['replans']==len(r['plans'])>0 and type(r['success']) is bool
    assert r['pair_sha256']==sha(pair_path(task,scene))
    assert read(ROOT/'SCENES_COMPLETE.json')['files'][str(pair_path(task,scene))]==r['pair_sha256']
    assert sha(r['video_path'])==r['video_sha256']
    for path,digest in r['runtime_files'].items():assert sha(path)==digest
    for plan in r['plans']:
        assert plan['layer_calls']==plan['budget'] in (97,138,165)
        assert plan['prefix_calls']==33 and plan['suffix_calls']==plan['budget']-33
        assert plan['mask_sha256']==masks()[plan['budget']]['mask_sha256']
        if method.startswith('fixed'):assert plan['budget']==int(method[5:])
        elif method=='teacher':assert plan['budget']==165
        elif not plan['history_valid']:assert plan['budget']==165 and plan['fallback_reason']
    for path,digest in {p['warmup_gate_path']:p['warmup_gate_sha256'] for p in r['plans']}.items():
        assert sha(path)==digest and read(path)['passed']
    if method=='teacher':
        receipt=read(data_folder(task,scene)/'COMPLETE.json')
        assert receipt['plans']==r['replans'] and receipt['manifest_sha256']==r['manifest_sha256']
        for filename,digest in receipt['files'].items():assert sha(data_folder(task,scene)/filename)==digest
    elif method in ('temporal','simple','random'):
        fitted=bundle();kind=fitted['simple_kind'] if method=='simple' else 'temporal'
        calibration=fitted['models'][kind]['calibration']
        for plan in r['plans']:
            if not plan['history_valid']:continue
            if method=='random':high=plan['random_draw']<calibration['valid_high_probability']
            else:
                assert plan['threshold']==calibration['threshold']
                high=plan['predicted_gain']>plan['threshold']
            assert plan['budget']==(165 if high else 97)
    return r

def load_episode(task,method,index):
    scene=scene_id(index)
    if method=='admit':
        p=pair_path(task,scene)
        if not p.exists():return None
        r=read(p);assert r['manifest_sha256']==sha(ROOT/'MANIFEST.json')
        return dict(success=True,scene_seed=r['scene_seed'])
    return read_episode(task,method,scene)

def verify():
    manifest=read(ROOT/'MANIFEST.json')
    for p,digest in manifest['files'].items():assert sha(p)==digest,p
    print('MANIFEST_VERIFIED',len(manifest['files']),flush=True)
