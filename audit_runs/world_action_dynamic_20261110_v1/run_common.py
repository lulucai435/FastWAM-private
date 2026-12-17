"""Pinned inputs and episode-level resume for the causal budget pilot."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from functools import lru_cache

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent/'action_residual_acs_20261019_v1'
SMOKE = ROOT.parent/'next_wam_20261022_v1'
PARENT = ROOT.parent/'global_dynamic_rollout_20261026_v1'
HISTORICAL = ROOT.parent/'cache_repair_rollout_20261030_v2'
METHODS = ('world_action','random','baseline','motion','fixed97','fixed165')
COMPARISON_METHODS = METHODS
SCHEDULE_SOURCE = ROOT/'SCHEDULES.json'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('w') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n');stream.flush();os.fsync(stream.fileno())
    temp.replace(path)


def verify():
    from seal import verify as check
    return check()


def masks():
    return {a['calls']:a for a in read(SCHEDULE_SOURCE)['arms'] if a['calls'] in (97,165)}


@lru_cache(maxsize=1)
def fit_bundle():
    path=ROOT/'deployment/FIT.json'
    receipt=read(ROOT/'deployment/COMPLETE.json')
    assert receipt['manifest_sha256']==sha(ROOT/'MANIFEST.json')
    assert sha(path)==receipt['fit_sha256']
    value=read(path)
    assert value['candidate_calls']==[97,165] and value['target_mean_calls']==138
    return value


def schedule_metadata(method):
    assert method in METHODS
    fit_bundle()
    return dict(method=method,controller_sha256=sha(ROOT/'deployment/FIT.json'),
                schedules_sha256=sha(SCHEDULE_SOURCE),dynamic_budget=method not in ('fixed97','fixed165'))


def pair_path(task,index):
    return PARENT/'pairs'/task/f'{index:04d}.json'


def canonical_pair(task,index):
    protocol=read(ROOT/'PROTOCOL.json')
    assert task in protocol['tasks'] and index in protocol['episode_ids']
    path=pair_path(task,index)
    assert sha(path)==read(ROOT/'CANONICAL_SCENES.json')['files'][str(path)]
    return read(path)


def episode_path(task,method,index):
    assert method in METHODS
    return ROOT/'runs'/task/method/'episodes'/f'{index:04d}.json'


def load_episode(task,method,index):
    path=episode_path(task,method,index)
    if not path.exists():return None
    r=read(path)
    assert r['manifest_sha256']==sha(ROOT/'MANIFEST.json')
    assert (r['task'],r['method'],r['episode_id'])==(task,method,index)
    pair=canonical_pair(task,index)
    assert r['scene_seed']==pair['scene_seed'] and r['pair_sha256']==sha(pair_path(task,index))
    assert (r['H'],r['N'],r['replan_steps'])==(32,10,8)
    assert r['steps']>0 and r['replans']==len(r['plans'])>0 and type(r['success']) is bool
    for key,value in schedule_metadata(method).items():
        assert r[key]==value and all(p[key]==value for p in r['plans'])
    for p in r['plans']:
        assert p['budget']==p['layer_calls'] in (97,165)
        if method.startswith('fixed'):assert p['budget']==int(method[5:])
        if method in ('world_action','baseline','motion'):
            name={'world_action':'plus_interaction','baseline':'baseline','motion':'motion_only'}[method]
            assert p['threshold']==fit_bundle()['methods'][name]['calibration']['threshold']
            assert p['budget']==(165 if p['predicted_gain']>p['threshold'] else 97)
            assert p['selector_features'] is not None
        if method=='random':
            c=fit_bundle()['methods']['plus_interaction']['calibration']
            assert p['budget']==(165 if p['random_draw']<c['calibrated_high_count']/c['calibration_rows'] else 97)
        assert p['prefix_calls']==33 and p['suffix_calls']==p['layer_calls']-33
        assert p['wall_ms']>0 and p['mask_sha256']==masks()[p['budget']]['mask_sha256']
    assert sha(r['video_path'])==r['video_sha256']
    for filename,digest in r['runtime_files'].items():assert sha(filename)==digest
    gates={p['warmup_gate_path']:p['warmup_gate_sha256'] for p in r['plans']}
    for filename,digest in gates.items():
        assert sha(filename)==digest
        gate=read(filename)
        assert gate['passed'] and gate['actual_prefix_calls']==33
        assert gate['actual_total_calls']=={'97':97,'165':165}
    return r
