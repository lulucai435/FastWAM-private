"""Paired repair-schedule evaluation with immutable prior scenes and baselines."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'global_dynamic_rollout_20261026_v1'
GLOBAL60 = ROOT.parent / 'global60_rollout_20261028_v1'
CLIFF = ROOT.parent / 'cache_cliff_20261029_v1'
DYNAMIC = ROOT.parent / 'global_dynamic_cache_20261025_v1'
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'
SMOKE = ROOT.parent / 'next_wam_20261022_v1'
METHODS = ('restore1_cg', 'exchange1_cg')
COMPARISON_METHODS = ('full_cg', 'global50_cg', 'global60_cg', *METHODS)
ARM_NAMES = {'restore1_cg': 'restore1', 'exchange1_cg': 'exchange1'}
CALLS = {'restore1_cg': 139, 'exchange1_cg': 138}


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
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def verify():
    manifest = read(ROOT / 'MANIFEST.json')
    pins = dict(manifest['files'])
    for name in manifest.get('dependency_manifests', []):
        for path, digest in read(name)['files'].items():
            assert path not in pins or pins[path] == digest, path
            pins[path] = digest
    for path, digest in pins.items():
        assert sha(path) == digest, path
    print('MANIFEST_VERIFIED', len(pins), flush=True)


def fixed_budget(method):
    """A distinct arm identifier, never the unmodified nominal Global60 label."""
    assert method in METHODS, method
    return ARM_NAMES[method]


def mask_hash(mask):
    assert len(mask) == 10 and all(len(row) == 30 for row in mask)
    assert all(type(value) is bool for row in mask for value in row)
    # Same uint8 row-major representation used by the sealed diagnostic bank.
    return hashlib.sha256(bytes(int(value) for row in mask for value in row)).hexdigest()


@lru_cache(maxsize=2)
def schedule_record(method):
    name = fixed_budget(method)
    path = CLIFF / 'SCHEDULES.json'
    source_manifest = read(CLIFF / 'MANIFEST.json')
    assert sha(path) == source_manifest['files'][str(path)]
    records = {row['name']: row for row in read(path)['arms']}
    arm = records[name]
    mask, original = arm['mask'], records['global60']['mask']
    assert arm['calls'] == CALLS[method]
    assert not any(mask[0]) and not any(mask[1][:3])
    assert not any(all(row) for row in mask)
    assert 300 - sum(map(sum, mask)) == CALLS[method]
    assert mask_hash(mask) == arm['mask_sha256']
    changes = {(step, layer): mask[step][layer]
               for step in range(10) for layer in range(30)
               if mask[step][layer] != original[step][layer]}
    expected = {(9, 2): False}
    if method == 'exchange1_cg':
        expected[(4, 29)] = True
    assert changes == expected, (method, changes)
    return arm


def fixed_schedule(method, plans=None):
    arm = schedule_record(method)
    if plans is not None:
        # Compatibility accepts the new arm bank only, never an old nominal bank.
        supplied = plans['arms'] if 'arms' in plans else plans
        if isinstance(supplied, list):
            supplied = {row['name']: row for row in supplied}
        assert supplied[fixed_budget(method)]['mask'] == arm['mask']
    return [list(row) for row in arm['mask']]


def schedule_metadata(method):
    arm = schedule_record(method)
    return dict(method=method, arm=arm['name'], budget=arm['name'],
                source_nominal_budget=60, layer_calls=CALLS[method],
                mask_sha256=arm['mask_sha256'],
                schedules_sha256=sha(CLIFF / 'SCHEDULES.json'))


def pair_path(task, index):
    return PARENT / 'pairs' / task / f'{index:04d}.json'


def canonical_pair(task, index):
    path = pair_path(task, index)
    assert path.exists(), f'Missing canonical scene: {path}; never generate a replacement'
    row = read(path)
    assert row['manifest_sha256'] == sha(PARENT / 'MANIFEST.json') and row['episode_id'] == index
    if 'admission_recovery_sha256' in row:
        assert row['admission_recovery_sha256'] in {
            sha(PARENT / f'recovery_v{v}/MANIFEST.json') for v in (1, 2, 3)}
    if 'admission_amendment_sha256' in row:
        assert row['admission_amendment_sha256'] == sha(PARENT / 'recovery_v3/MANIFEST.json')
        assert row['pairing_base_manifest_sha256'] == sha(PARENT / 'recovery_v2/MANIFEST.json')
    return row


def method_root(method):
    assert method in COMPARISON_METHODS, method
    if method in METHODS:
        return ROOT
    return GLOBAL60 if method == 'global60_cg' else PARENT


def episode_path(task, method, index):
    return method_root(method) / 'runs' / task / method / 'episodes' / f'{index:04d}.json'


def load_episode(task, method, index):
    path = episode_path(task, method, index)
    if not path.exists():
        return None
    row = read(path)
    assert row['manifest_sha256'] == sha(method_root(method) / 'MANIFEST.json')
    if method in METHODS:
        assert row['parent_manifest_sha256'] == sha(PARENT / 'MANIFEST.json')
        expected = schedule_metadata(method)
        for key, value in expected.items():
            assert row[key] == value, (path, key)
            assert all(plan[key] == value for plan in row['plans']), (path, key)
        assert row.get('runtime_files'), path
        for filename, digest in row['runtime_files'].items():
            assert sha(filename) == digest, filename
        gates = {plan['warmup_gate_path']: plan['warmup_gate_sha256'] for plan in row['plans']}
        for filename, digest in gates.items():
            assert sha(filename) == digest, filename
            gate = read(filename)
            assert gate['passed'] and gate['mask_sha256'] == expected['mask_sha256']
    elif method == 'global60_cg':
        assert row['parent_manifest_sha256'] == sha(PARENT / 'MANIFEST.json')
        assert all(plan['budget'] == 60 and plan['layer_calls'] == 138 for plan in row['plans'])
    elif 'recovery_manifest_sha256' in row:
        assert row['recovery_manifest_sha256'] in {
            sha(PARENT / f'recovery_v{v}/MANIFEST.json') for v in (1, 2, 3)}
    assert (row['task'], row['method'], row['episode_id']) == (task, method, index)
    assert row['replans'] > 0 and row['steps'] > 0 and isinstance(row['success'], bool)
    assert len(row['plans']) == row['replans']
    assert (row['H'], row['N'], row['replan_steps']) == (32, 10, 8)
    assert (row['condition'], row['instruction_type']) == ('demo_clean', 'unseen')
    assert Path(row['pair_path']) == pair_path(task, index)
    pair = canonical_pair(task, index)
    assert row['scene_seed'] == pair['scene_seed']
    assert sha(row['pair_path']) == row['pair_sha256']
    assert sha(row['video_path']) == row['video_sha256']
    return row
