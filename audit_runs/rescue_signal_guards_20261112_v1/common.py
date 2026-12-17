"""Frozen cases for an explicitly retrospective, finite budget intervention search."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'
SMOKE = ROOT.parent / 'next_wam_20261022_v1'
PARENT = ROOT.parent / 'corrected_budget_sr_sco_20261109_v1'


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
def scene_id(index): return index  # unique diagnostic output index, not original scene ID
def canonical_scene_id(index): return case(os.environ['SR_TASK'], index)['scene_id']
def pair_path(task, index): return Path(case(task, index)['pair_path'])
def episode_path(task, method, index): return ROOT / 'runs' / task / method / 'episodes' / f'{index:04d}.json'


def canonical_pair(task, index):
    row = case(task, index); path = Path(row['pair_path'])
    assert sha(path) == row['pair_sha256']
    return read(path)


@lru_cache(None)
def masks(): return {a['calls']: a for a in read(ROOT / 'SCHEDULES.json')['arms']}


def budget_for(row, plan_index):
    assert plan_index >= 0
    if row['kind'] == 'fixed': return row['budget']
    assert row['kind'] == 'window' and row['width'] > 0 and row['start'] >= 0
    return 165 if row['start'] <= plan_index < row['start'] + row['width'] else 97


def metadata(method):
    assert method == 'search'
    return dict(method=method, schedules_sha256=sha(ROOT / 'SCHEDULES.json'),
                retrospective_search=True, controller='predeclared_plan_index_window')


def load_episode(task, method, index):
    path = episode_path(task, method, index)
    if not path.exists(): return None
    r = read(path); c = case(task, index)
    assert r['manifest_sha256'] == sha(ROOT / 'MANIFEST.json')
    assert (r['task'], r['episode_id'], r['case']) == (task, index, c)
    assert sha(r['video_path']) == r['video_sha256']
    assert r['pair_sha256'] == c['pair_sha256'] and r['replans'] == len(r['plans']) > 0
    for i, p in enumerate(r['plans']):
        assert p['planning_index'] == i and p['budget'] == budget_for(c, i)
        assert p['layer_calls'] == p['budget'] and p['shadow_extra_layer_calls'] == 0
        assert p['mask_sha256'] == masks()[p['budget']]['mask_sha256']
        assert p['prefix_matches_control97'] or c['kind'] == 'fixed' or i >= c['start']
    for path, digest in r['runtime_files'].items(): assert sha(path) == digest
    for path, digest in {p['warmup_gate_path']: p['warmup_gate_sha256'] for p in r['plans']}.items():
        assert sha(path) == digest and read(path)['passed']
    return r


def skip_reason(task, index):
    c = case(task, index)
    if c['kind'] == 'fixed': return None
    controls = [load_episode(task, 'search', i) for i in c['control_indices']]
    assert all(controls), 'Both current-machine controls must finish before interventions'
    if [r['success'] for r in controls] != c['historical_successes']:
        return 'historical_outcome_pair_not_reproduced; retain controls and exclude intervention search'
    if c['group'] == 'high_only':
        for prior in cases(task)[:index]:
            if prior['scene_id'] != c['scene_id'] or prior['kind'] != 'window': continue
            p = episode_path(task, 'search', prior['case_id'])
            if p.exists():
                r = read(p); counts = [x['budget'] for x in r['plans']]
                if r['success'] and 97 in counts and 165 in counts:
                    return f"stop_after_first_mixed_budget_rescue_case_{prior['case_id']}"
    return None


def record_skip(task, index, reason):
    write(ROOT / 'runs' / task / 'search' / 'skipped' / f'{index:04d}.json',
          dict(case=case(task, index), reason=reason, manifest_sha256=sha(ROOT / 'MANIFEST.json')))
    print('CASE_SKIPPED', task, index, reason, flush=True)


def verify():
    for p, h in read(ROOT / 'MANIFEST.json')['files'].items(): assert sha(p) == h, p
    print('MANIFEST_VERIFIED', flush=True)
