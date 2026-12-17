"""Corrected124/terminal97 local SR with audited, explicitly reused paired controls."""
import hashlib
import importlib.util
import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HISTORICAL = ROOT.parent / 'cache_repair_rollout_20261030_v2'
PARENT = ROOT.parent / 'global_dynamic_rollout_20261026_v1'
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'
SMOKE = ROOT.parent / 'next_wam_20261022_v1'
SCHEDULE_SOURCE = ROOT.parent / 'corrected_budget_frontier_20261108_v1/SCHEDULES.json'
METHOD_TO_ARM = {'qfixed_weighted_b124_cg': 'qfixed_weighted_b124', 'terminal_plain_b97_cg': 'terminal_plain_b97'}
METHODS = tuple(METHOD_TO_ARM)
COMPARISON_METHODS = (*METHODS, 'exchange1_cg', 'global50_cg')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def verify():
    pins = read(ROOT / 'MANIFEST.json')['files']
    for filename, expected in pins.items():
        assert sha(filename) == expected, filename
    print('MANIFEST_VERIFIED', len(pins), flush=True)


@lru_cache(maxsize=1)
def historical_common():
    spec = importlib.util.spec_from_file_location('_weighted138_historical_common', HISTORICAL / 'run_common.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixed_budget(method):
    assert method in METHODS
    return METHOD_TO_ARM[method]


def mask_hash(mask):
    assert len(mask) == 10 and all(len(row) == 30 for row in mask)
    assert all(type(value) is bool for row in mask for value in row)
    return hashlib.sha256(bytes(int(value) for row in mask for value in row)).hexdigest()


@lru_cache(maxsize=2)
def schedule_record(method):
    name = fixed_budget(method)
    source_manifest = read(SCHEDULE_SOURCE.parent / 'SOURCE_MANIFEST.json')
    assert sha(SCHEDULE_SOURCE) == source_manifest['files'][str(SCHEDULE_SOURCE)]
    record = next(row for row in read(SCHEDULE_SOURCE)['arms'] if row['name'] == name)
    mask = record['mask']
    expected_calls = {'qfixed_weighted_b124': 124, 'terminal_plain_b97': 97}[name]
    assert record['calls'] == expected_calls and record['cache_dtype'] == 'bfloat16'
    assert not any(mask[0]) and not any(mask[1][:3]) and not any(mask[-1])
    assert not any(all(row) for row in mask)
    assert 300 - sum(map(sum, mask)) == expected_calls
    assert [30 - sum(row) for row in mask] == record['calls_per_step']
    assert mask_hash(mask) == record['mask_sha256']
    return record


def fixed_schedule(method, plans=None):
    arm = schedule_record(method)
    if plans is not None:
        supplied = plans['arms'] if 'arms' in plans else plans
        if isinstance(supplied, list):
            supplied = {row['name']: row for row in supplied}
        assert supplied[fixed_budget(method)]['mask'] == arm['mask']
    return [list(row) for row in arm['mask']]


def schedule_metadata(method):
    arm = schedule_record(method)
    return dict(method=method, arm=arm['name'], budget=arm['name'], layer_calls=arm['calls'],
                mask_sha256=arm['mask_sha256'], schedules_sha256=sha(SCHEDULE_SOURCE))


def pair_path(task, index):
    return PARENT / 'pairs' / task / f'{index:04d}.json'


def canonical_pair(task, index):
    protocol = read(ROOT / 'PROTOCOL.json')
    assert task in protocol['tasks'] and 0 <= index < protocol['episodes_per_task_method']
    row = historical_common().canonical_pair(task, index)
    expected = read(ROOT / 'CANONICAL_SCENES.json')['files'][str(pair_path(task, index))]
    assert sha(pair_path(task, index)) == expected
    return row


def episode_path(task, method, index):
    assert method in COMPARISON_METHODS
    if method in METHODS:
        return ROOT / 'runs' / task / method / 'episodes' / f'{index:04d}.json'
    return historical_common().episode_path(task, method, index)


def load_episode(task, method, index):
    path = episode_path(task, method, index)
    if not path.exists():
        return None
    if method not in METHODS:
        row = historical_common().load_episode(task, method, index)
        audit = read(ROOT / 'BASELINE_REUSE_AUDIT.json')
        # The audit stores all pinned source files, including these exact records.
        assert sha(path) == audit['source_pins'][str(path)], path
        return row
    row = read(path)
    assert row['manifest_sha256'] == sha(ROOT / 'MANIFEST.json')
    assert row['parent_manifest_sha256'] == sha(PARENT / 'MANIFEST.json')
    expected = schedule_metadata(method)
    for key, value in expected.items():
        assert row[key] == value and all(plan[key] == value for plan in row['plans']), (path, key)
    assert (row['task'], row['method'], row['episode_id']) == (task, method, index)
    assert (row['H'], row['N'], row['replan_steps']) == (32, 10, 8)
    assert (row['condition'], row['instruction_type']) == ('demo_clean', 'unseen')
    assert row['replans'] > 0 and row['steps'] > 0 and isinstance(row['success'], bool)
    assert row['replans'] == len(row['plans'])
    assert Path(row['pair_path']) == pair_path(task, index)
    pair = canonical_pair(task, index)
    assert row['scene_seed'] == pair['scene_seed'] and row['pair_sha256'] == sha(pair_path(task, index))
    assert sha(row['video_path']) == row['video_sha256']
    assert row['runtime_files']
    for filename, expected_hash in row['runtime_files'].items():
        assert sha(filename) == expected_hash, filename
    for filename, expected_hash in {p['warmup_gate_path']: p['warmup_gate_sha256'] for p in row['plans']}.items():
        assert sha(filename) == expected_hash, filename
        gate = read(filename)
        assert gate['passed'] and gate['mask_sha256'] == expected['mask_sha256']
        assert gate['actual_eager_calls'] == expected['layer_calls'] and gate['compiled_replay_exact']
    return row
