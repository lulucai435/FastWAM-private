"""Prospective stage-conditioned budget pilot; immutable specs, append-only results."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'
SMOKE = ROOT.parent / 'next_wam_20261022_v1'
PARENT = ROOT.parent / 'low97_rescue_20261112_v2'


def read(path): return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(part)
    return h.hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


@lru_cache(None)
def protocol(): return read(ROOT / 'PROTOCOL.json')


@lru_cache(None)
def cases(task): return read(ROOT / 'CASES.json')['tasks'][task]


def case(task, index): return cases(task)[index]
def scene_id(index): return index
def canonical_scene_id(index): return case(os.environ['SR_TASK'], index)['scene_id']
def pair_path(task, index): return ROOT / 'pairs' / task / f"{case(task, index)['scene_id']:04d}.json"
def episode_path(task, method, index):
    assert method == 'search'
    return ROOT / 'runs' / task / method / 'episodes' / f'{index:04d}.json'


def canonical_pair(task, index):
    path = pair_path(task, index)
    return read(path) if path.exists() else None


@lru_cache(None)
def masks(): return {a['calls']: a for a in read(ROOT / 'SCHEDULES.json')['arms']}


def metadata(method):
    assert method == 'search'
    return dict(method=method, schedules_sha256=sha(ROOT / 'SCHEDULES.json'),
                retrospective_search=False, controller='current_privileged_stage_once',
                decision_input='current_and_past_state_only',
                selection='first3_expert_admissible_seeds_in_predeclared_order_per_task')


def load_episode(task, method, index):
    path = episode_path(task, method, index)
    if not path.exists(): return None
    r = read(path); c = case(task, index)
    assert r['manifest_sha256'] == sha(ROOT / 'MANIFEST.json')
    assert (r['task'], r['episode_id'], r['case']) == (task, index, c)
    assert sha(r['video_path']) == r['video_sha256']
    assert r['pair_sha256'] == sha(pair_path(task, index))
    assert r['replans'] == len(r['plans']) > 0
    budgets = [p['budget'] for p in r['plans']]
    assert budgets[0] == 97 and budgets.count(165) <= 1 and set(budgets) <= {97,165}
    if c['arm'] == 'fixed97': assert set(budgets) == {97}
    for i, p in enumerate(r['plans']):
        assert p['planning_index'] == i
        assert p['layer_calls'] == p['budget'] and p['shadow_extra_layer_calls'] == 0
        assert p['mask_sha256'] == masks()[p['budget']]['mask_sha256']
        assert sha(p['inputs_path']) == p['inputs_sha256']
    for path, digest in r['runtime_files'].items(): assert sha(path) == digest
    for path, digest in {p['warmup_gate_path']:p['warmup_gate_sha256'] for p in r['plans']}.items():
        assert sha(path) == digest and read(path)['passed']
    return r


def verify():
    for p, h in read(ROOT / 'MANIFEST.json')['files'].items(): assert sha(p) == h, p
    print('MANIFEST_VERIFIED', flush=True)
