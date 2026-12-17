"""Frozen 120-scene cohort and a single predetermined first-plan upgrade."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'
SMOKE = ROOT.parent / 'next_wam_20261022_v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


@lru_cache(None)
def protocol():
    return read(ROOT / 'PROTOCOL.json')


@lru_cache(None)
def cases(task):
    return read(ROOT / 'CASES.json')['tasks'][task]


def selected_cases(task, phase):
    assert phase in ('remaining_failures', 'success_guards')
    return [s for s in cases(task) if s['phase'] == phase]


def case(task, index):
    return cases(task)[index]


def pair_path(task, index):
    return Path(case(task, index)['pair_path'])


def episode_path(task, method, index):
    assert method == 'search'
    return ROOT / 'runs' / task / method / 'episodes' / f'{index:04d}.json'


def canonical_pair(task, index):
    spec = case(task, index)
    path = pair_path(task, index)
    assert sha(path) == spec['pair_sha256'] == spec['source_pair']['sha256']
    pair = read(path)
    assert pair.get('task', task) == task
    assert (pair['episode_id'], pair['scene_seed']) == (spec['source_canonical_scene_id'], spec['scene_seed'])
    assert pair['manifest_sha256'] == spec['source_pair_manifest_sha256']
    return pair


@lru_cache(None)
def masks():
    return {a['calls']: a for a in read(ROOT / 'SCHEDULES.json')['arms']}


def budget_for(spec, index):
    assert type(index) is int and index >= 0
    assert spec['kind'] == 'window' and spec['start'] == 0 and spec['width'] == 1
    return 165 if index == 0 else 97


def metadata(method):
    assert method == 'search'
    return dict(method=method, schedules_sha256=sha(ROOT / 'SCHEDULES.json'),
                retrospective_search=False, controller='fixed_first_plan_upgrade',
                selection='All original 120 canonical scenes; 8 identical existing trajectories reused',
                interpretation='Fixed deployable rule on an exposed development cohort; no outcome-based window choice')


@lru_cache(None)
def _source(path, digest):
    assert sha(path) == digest, path
    row = read(path)
    assert row['manifest_sha256'] == sha(Path(path).parents[4] / 'MANIFEST.json')
    assert sha(row['pair_path']) == row['pair_sha256']
    assert sha(row['video_path']) == row['video_sha256']
    assert row['replans'] == len(row['plans']) > 0
    for f, h in row.get('runtime_files', {}).items():
        assert sha(f) == h
    for p in row['plans']:
        assert ('warmup_gate_path' in p) == ('warmup_gate_sha256' in p)
    for f, h in {p['warmup_gate_path']: p['warmup_gate_sha256'] for p in row['plans'] if 'warmup_gate_path' in p}.items():
        assert sha(f) == h and read(f)['passed']
    return row


def load_source(spec, key='source_control'):
    assert key in ('source_control', 'source_global50')
    source = spec[key]
    row = _source(source['path'], source['sha256'])
    assert (row['task'], row['episode_id'], row['scene_seed'], row['pair_sha256']) == (
        spec['task'], spec['source_canonical_scene_id'], spec['scene_seed'], spec['pair_sha256'])
    budget = 97 if key == 'source_control' else 165
    assert row['method'] == ('terminal_plain_b97_cg' if budget == 97 else 'global50_cg')
    assert all(p['layer_calls'] == budget for p in row['plans'])
    for p in row['plans']:
        if 'mask_sha256' in p:
            assert p['mask_sha256'] == masks()[budget]['mask_sha256']
        else:
            assert key == 'source_global50' and p['budget'] == 50
    assert row['success'] == spec['source_fixed97_success' if budget == 97 else 'source_global50_success']
    return row


def verify_first_action(index, action_sha256, global50):
    if index == 0:
        assert action_sha256 == global50['plans'][0]['action_sha256'], 'First165 action differs from paired global50'
        return True
    return None


def validate_policy(row, spec):
    assert row['task'] == spec['task'] and row['scene_seed'] == spec['scene_seed']
    assert row['pair_sha256'] == spec['pair_sha256']
    assert row['replans'] == len(row['plans']) > 0
    expected = [165] + [97] * (len(row['plans']) - 1)
    assert [p['budget'] for p in row['plans']] == expected
    assert row['total_layer_calls'] == sum(expected) and row['high_plans'] == 1
    for i, p in enumerate(row['plans']):
        assert p['planning_index'] == i and p['layer_calls'] == expected[i]
        assert p['mask_sha256'] == masks()[expected[i]]['mask_sha256']
        assert p['shadow_extra_layer_calls'] == 0
        if 'inputs_path' in p:
            assert sha(p['inputs_path']) == p['inputs_sha256']
    verify_first_action(0, row['plans'][0]['action_sha256'], load_source(spec, 'source_global50'))
    assert sha(row['video_path']) == row['video_sha256']
    for f, h in row['runtime_files'].items():
        assert sha(f) == h
    for f, h in {p['warmup_gate_path']: p['warmup_gate_sha256'] for p in row['plans']}.items():
        assert sha(f) == h and read(f)['passed']
    return row


def load_reused(spec):
    source = spec['source_intervention']
    row = _source(source['path'], source['sha256'])
    assert row['canonical_scene_id'] == spec['source_canonical_scene_id']
    return validate_policy(row, spec)


@lru_cache(None)
def _completed(path, digest, task, index):
    row = read(path)
    spec = case(task, index)
    local = Path(path) == episode_path(task, 'search', index)
    expected_manifest = sha(ROOT / 'MANIFEST.json') if local else inherited()['parent_manifest_sha256']
    assert row['manifest_sha256'] == expected_manifest
    assert row['case'] == spec and row['episode_id'] == index
    assert row['initial_condition_verified'] is True
    assert row['plans'][0]['first_plan_matches_global50'] is True
    assert all(p['first_plan_matches_global50'] is None for p in row['plans'][1:])
    return validate_policy(row, spec)


@lru_cache(None)
def inherited():
    return read(ROOT / 'INHERITED.json')


def episode_source(task, method, index):
    path = episode_path(task, method, index)
    if path.exists():
        return {'path': str(path), 'sha256': sha(path)}
    source = inherited()['episodes'].get(f'{task}:{index}')
    if source is not None:
        assert sha(source['path']) == source['sha256']
    return source


def load_episode(task, method, index):
    source = episode_source(task, method, index)
    return _completed(source['path'], source['sha256'], task, index) if source else None


def verify():
    for path, digest in read(ROOT / 'MANIFEST.json')['files'].items():
        assert sha(path) == digest, path
    print('MANIFEST_VERIFIED', flush=True)
