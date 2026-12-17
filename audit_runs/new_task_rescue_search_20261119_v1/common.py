"""Immutable source controls and a finite retrospective window search."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'
SMOKE = ROOT.parent / 'next_wam_20261022_v1'
PARENT = ROOT.parent / 'cross_task_budget_pilot_20261119_v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


@lru_cache(None)
def protocol():
    return read(ROOT / 'PROTOCOL.json')


@lru_cache(None)
def cases(task):
    return read(ROOT / 'CASES.json')['tasks'][task]


def case(task, index):
    return cases(task)[index]


def scene_id(index):
    return index  # Unique output index; canonical scene is a separate field.


def canonical_scene_id(index):
    return case(os.environ['SR_TASK'], index)['scene_id']


def pair_path(task, index):
    return Path(case(task, index)['pair_path'])


def episode_path(task, method, index):
    assert method == 'search'
    return ROOT / 'runs' / task / method / 'episodes' / f'{index:04d}.json'


def canonical_pair(task, index):
    spec = case(task, index)
    path = pair_path(task, index)
    assert path.is_file() and sha(path) == spec['pair_sha256']
    value = read(path)
    assert value['manifest_sha256'] == sha(PARENT / 'MANIFEST.json')
    assert (value['task'], value['episode_id'], value['scene_seed']) == (
        task, spec['scene_id'], spec['scene_seed'])
    return value


@lru_cache(None)
def masks():
    return {a['calls']: a for a in read(ROOT / 'SCHEDULES.json')['arms']}


def budget_for(spec, index):
    assert type(index) is int and index >= 0
    assert spec['kind'] == 'window' and spec['arm'] == 'window165'
    assert type(spec['start']) is int and spec['start'] >= 0
    assert type(spec['width']) is int and spec['width'] in (1, 2, 4)
    return 165 if spec['start'] <= index < spec['start'] + spec['width'] else 97


def metadata(method):
    assert method == 'search'
    return dict(method=method, schedules_sha256=sha(ROOT / 'SCHEDULES.json'),
        retrospective_search=True, controller='predeclared_plan_window',
        decision_input='predeclared_window_and_plan_index_only',
        selection='Both selected fixed97 failures from the new-task pilot; fixed165 also failed',
        interpretation='Two-scene retrospective feasibility search; no online-selection or SR-generalization claim')


@lru_cache(None)
def _read_source(path, digest):
    assert sha(path) == digest
    r = read(path)
    assert r['manifest_sha256'] == sha(PARENT / 'MANIFEST.json')
    assert r['success'] is False
    assert sha(r['video_path']) == r['video_sha256']
    assert sha(r['pair_path']) == r['pair_sha256']
    for p in r['plans']:
        assert sha(p['inputs_path']) == p['inputs_sha256']
    for p, h in r['runtime_files'].items():
        assert sha(p) == h
    for p, h in {p['warmup_gate_path']: p['warmup_gate_sha256'] for p in r['plans']}.items():
        assert sha(p) == h and read(p)['passed']
    return r


def load_source_episode(task, index, which='source_control'):
    assert which in ('source_control', 'source_high')
    spec = case(task, index)
    source = spec[which]
    r = _read_source(source['path'], source['sha256'])
    assert (r['task'], r['canonical_scene_id'], r['scene_seed']) == (task, spec['scene_id'], spec['scene_seed'])
    assert r['pair_sha256'] == spec['pair_sha256']
    assert r['episode_id'] == spec['source_control_case_id'] + int(which == 'source_high')
    expected_budget = 97 if which == 'source_control' else 165
    assert all(p['budget'] == p['layer_calls'] == expected_budget for p in r['plans'])
    return r


def load_control_episode(task, index):
    return load_source_episode(task, index, 'source_control')


def load_episode(task, method, index):
    path = episode_path(task, method, index)
    if not path.exists():
        return None
    r, spec = read(path), case(task, index)
    assert r['manifest_sha256'] == sha(ROOT / 'MANIFEST.json')
    assert (r['task'], r['episode_id'], r['case']) == (task, index, spec)
    assert r['canonical_scene_id'] == spec['scene_id'] and r['scene_seed'] == spec['scene_seed']
    assert r['pair_sha256'] == spec['pair_sha256'] == sha(pair_path(task, index))
    assert sha(r['video_path']) == r['video_sha256']
    assert r['replans'] == len(r['plans']) > 0
    budgets = [p['budget'] for p in r['plans']]
    assert budgets == [budget_for(spec, i) for i in range(len(budgets))]
    assert r['total_layer_calls'] == sum(p['layer_calls'] for p in r['plans']) == sum(budgets)
    assert r['high_plans'] == budgets.count(165)
    assert r['executed_high_plan_indices0'] == [i for i, b in enumerate(budgets) if b == 165]
    assert r['incremental_calls_over97_same_length'] == 68 * budgets.count(165)
    for i, p in enumerate(r['plans']):
        assert p['planning_index'] == i and p['layer_calls'] == p['budget']
        assert p['shadow_extra_layer_calls'] == 0
        assert p['mask_sha256'] == masks()[p['budget']]['mask_sha256']
        assert sha(p['inputs_path']) == p['inputs_sha256']
        if i <= spec['start']:
            assert p['prefix_checked'] and p['prefix_matches_control97']
            if i < spec['start']:
                assert p['prefix_action_checked']
    for p, h in r['runtime_files'].items():
        assert sha(p) == h
    for p, h in {p['warmup_gate_path']: p['warmup_gate_sha256'] for p in r['plans']}.items():
        assert sha(p) == h and read(p)['passed']
    return r


def verify():
    for path, digest in read(ROOT / 'MANIFEST.json')['files'].items():
        assert sha(path) == digest, path
    print('MANIFEST_VERIFIED', flush=True)
