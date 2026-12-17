"""Frozen development inputs and isolated closed-loop episode records."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'world_action_temporal_20261110_v1'
SOURCE = ROOT.parent / 'world_action_signal_discovery_20261111_v1'
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'
SMOKE = ROOT.parent / 'next_wam_20261022_v1'
METHODS = ('revision', 'baseline', 'random', 'fixed97', 'fixed138', 'fixed165')


def read(p): return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def write(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(p)


def protocol(): return read(ROOT / 'PROTOCOL.json')
def scene_id(index): return protocol()['phase_scene_ids']['pilot'][index]
def pair_path(task, scene): return PARENT / 'pairs' / task / f'{scene:04d}.json'
def episode_path(task, method, scene): return ROOT / 'runs' / task / method / 'episodes' / f'{scene:04d}.json'
def masks(): return {a['calls']: a for a in read(ROOT / 'SCHEDULES.json')['arms']}


def canonical_pair(task, index):
    path = pair_path(task, scene_id(index))
    assert sha(path) == read(ROOT / 'SCENES.json')['files'][str(path)]
    row = read(path)
    assert row['manifest_sha256'] == sha(PARENT / 'MANIFEST.json')
    return row


@lru_cache(maxsize=1)
def bundle():
    receipt = read(ROOT / 'deployment/COMPLETE.json')
    assert sha(ROOT / 'deployment/FIT.json') == receipt['fit_sha256']
    return read(ROOT / 'deployment/FIT.json')


def metadata(method):
    assert method in METHODS
    return dict(method=method, schedules_sha256=sha(ROOT / 'SCHEDULES.json'),
                controller_sha256=sha(ROOT / 'deployment/FIT.json'))


def load_episode(task, method, index):
    scene = scene_id(index); p = episode_path(task, method, scene)
    if not p.exists(): return None
    r = read(p)
    assert (r['task'], r['method'], r['episode_id']) == (task, method, scene)
    assert r['manifest_sha256'] == sha(ROOT / 'MANIFEST.json')
    for k, v in metadata(method).items(): assert r[k] == v
    pair = canonical_pair(task, index)
    assert r['pair_sha256'] == sha(pair_path(task, scene)) and r['scene_seed'] == pair['scene_seed']
    assert sha(r['video_path']) == r['video_sha256']
    assert r['replans'] == len(r['plans']) > 0 and type(r['success']) is bool
    for name, digest in r['runtime_files'].items(): assert sha(name) == digest
    fitted = bundle()
    for i, plan in enumerate(r['plans']):
        b = plan['budget']
        assert b == plan['layer_calls'] in (97, 138, 165)
        assert plan['prefix_calls'] == 33 and plan['suffix_calls'] == b - 33
        assert plan['mask_sha256'] == masks()[b]['mask_sha256']
        assert plan['shadow_extra_layer_calls'] == 0 and plan['decision_override'] is None
        if method.startswith('fixed'): assert b == int(method[5:])
        elif not plan['history_valid']: assert b == 165 and plan['fallback_reason']
        elif method == 'random':
            assert b == (165 if plan['random_draw'] < fitted['random_high_probability'] else 97)
        elif plan['fallback_reason'] == 'nonfinite_features': assert b == 165
        else:
            assert plan['threshold'] == fitted['models'][method]['threshold']
            assert b == (165 if plan['predicted_distance_log'] > plan['threshold'] else 97)
        if method == 'revision' and plan['history_valid']:
            assert plan['history_action_sha256'] == r['plans'][i - 1]['action_sha256']
    for path, digest in {p['warmup_gate_path']: p['warmup_gate_sha256'] for p in r['plans']}.items():
        assert sha(path) == digest and read(path)['passed']
    return r


def verify():
    for p, digest in read(ROOT / 'MANIFEST.json')['files'].items(): assert sha(p) == digest, p
    print('MANIFEST_VERIFIED', flush=True)
