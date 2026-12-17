"""Frozen policy rules and newly admitted paired simulator scenes."""
import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'
SMOKE = ROOT.parent / 'next_wam_20261022_v1'
GATE_MODEL = ROOT / 'TRAINED_GATE.npz'
GATE_METADATA = ROOT / 'TRAINED_GATE.json'


def read(path): return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


@lru_cache(None)
def protocol(): return read(ROOT / 'PROTOCOL.json')


@lru_cache(None)
def cases(task): return read(ROOT / 'CASES.json')['tasks'][task]


def case(task, index):
    value = cases(task)[index]
    assert value['case_id'] == index and value['task'] == task
    return value


def scene_id(index): return index


def canonical_scene_id(index):
    if os.environ['VALIDATION_PHASE'] == 'admit':
        return protocol()['scene_ids'][index]
    assert os.environ['VALIDATION_PHASE'] == 'rollout'
    return case(os.environ['SR_TASK'], index)['scene_id']


def pair_path(task, scene): return ROOT / 'pairs' / task / f'{scene:04d}.json'


def episode_path(task, method, index):
    # Runtime method is a case's controller, but one process owns the task.
    return ROOT / 'runs' / task / 'search' / 'episodes' / f'{index:04d}.json'


@lru_cache(None)
def masks(): return {a['calls']: a for a in read(ROOT / 'SCHEDULES.json')['arms']}


def metadata(controller):
    assert controller in protocol()['arms']
    return dict(controller=controller, schedules_sha256=sha(ROOT / 'SCHEDULES.json'),
                gate_model_sha256=sha(GATE_MODEL), gate_metadata_sha256=sha(GATE_METADATA))


def canonical_pair(task, index):
    if os.environ['VALIDATION_PHASE'] == 'admit':
        scene = protocol()['scene_ids'][index]
    else:
        assert os.environ['VALIDATION_PHASE'] == 'rollout'
        scene = case(task, index)['scene_id']
    path = pair_path(task, scene)
    if not path.exists():
        assert os.environ['VALIDATION_PHASE'] == 'admit', 'Rollout requires every admitted scene frozen'
        return None
    record = read(path)
    assert record['manifest_sha256'] == sha(ROOT / 'MANIFEST.json')
    assert record['episode_id'] == scene
    frozen = ROOT / 'SCENES_COMPLETE.json'
    if frozen.exists(): assert sha(path) == read(frozen)['files'][str(path)]
    if os.environ['VALIDATION_PHASE'] == 'rollout': assert frozen.exists()
    return record


def validate_episode(task, index, record):
    c = case(task, index)
    assert record['manifest_sha256'] == sha(ROOT / 'MANIFEST.json')
    assert record['task'] == task and record['episode_id'] == index
    assert record['method'] == c['controller'] and record['controller'] == c['controller']
    assert all(record['case'][key] == value for key, value in c.items())
    for key, value in metadata(c['controller']).items(): assert record[key] == value
    pair = pair_path(task, c['scene_id'])
    frozen = read(ROOT / 'SCENES_COMPLETE.json')
    assert record['pair_sha256'] == sha(pair) == frozen['files'][str(pair)]
    assert record['scene_seed'] == read(pair)['scene_seed']
    assert sha(record['video_path']) == record['video_sha256']
    assert type(record['success']) is bool
    assert record['replans'] == len(record['plans']) > 0
    assert (record['H'], record['N'], record['replan_steps']) == (32, 10, 8)
    for filename, digest in record['runtime_files'].items(): assert sha(filename) == digest
    for i, plan in enumerate(record['plans']):
        assert plan['planning_index'] == i
        budget = plan['budget']
        assert budget in (97, 165) and plan['layer_calls'] == budget
        assert plan['mask_sha256'] == masks()[budget]['mask_sha256']
        if 'prefix_calls' in plan: assert plan['prefix_calls'] == 30
        if 'suffix_calls' in plan: assert plan['suffix_calls'] == budget - 30
        if 'shadow_extra_layer_calls' in plan: assert plan['shadow_extra_layer_calls'] == 0
        if c['controller'] == 'fixed97': assert budget == 97
        elif c['controller'] == 'fixed165': assert budget == 165
        elif c['controller'] == 'cold97': assert budget == (165 if i == 0 else 97)
        elif i == 0: assert budget == 165
        if c['controller'] == 'random' and i > 0:
            material = f"{task}|{record['scene_seed']}|{i}|{c['random_seed']}".encode()
            draw = int.from_bytes(hashlib.sha256(material).digest()[:8], 'big') / 2**64
            assert plan['random_u'] == draw
            assert plan['random_seed'] == c['random_seed']
            assert plan['random_high_probability'] == c['random_high_probability']
            assert budget == (165 if draw < c['random_high_probability'] else 97)
        if c['controller'] == 'cluster' and i > 0:
            assert plan['signal_evaluated'] is True and plan['history_valid'] is True
            assert math.isfinite(plan['gate_score'])
            assert budget == (165 if plan['gate_score'] >= 0.5 else 97)
        else:
            assert plan['signal_evaluated'] is False
            assert plan['gate_score'] is None
        if 'wall_ms' in plan: assert math.isfinite(plan['wall_ms']) and plan['wall_ms'] >= 0
        if 'warmup_gate_path' in plan:
            assert sha(plan['warmup_gate_path']) == plan['warmup_gate_sha256']
            assert read(plan['warmup_gate_path'])['passed']
    return record


def load_episode(task, method, index):
    if method == 'admit':
        path = pair_path(task, protocol()['scene_ids'][index])
        if not path.exists(): return None
        row = read(path)
        assert row['manifest_sha256'] == sha(ROOT / 'MANIFEST.json')
        assert row['episode_id'] == protocol()['scene_ids'][index]
        return dict(success=True, scene_seed=row['scene_seed'])
    path = episode_path(task, method, index)
    if not path.exists(): return None
    return validate_episode(task, index, read(path))


def verify():
    for filename, digest in read(ROOT / 'MANIFEST.json')['files'].items():
        assert sha(filename) == digest, filename
    print('MANIFEST_VERIFIED', flush=True)
