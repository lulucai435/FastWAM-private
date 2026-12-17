"""Source-paired cases, schedule identity and native rollout receipts."""
import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent
EXPERIMENT = AUDITS / 'full_bac50_sr_20261125_v1'
PREVIOUS = EXPERIMENT / 'closed_loop'
sys.path.insert(1, str(EXPERIMENT))
SOURCE = AUDITS / 'acs50_10scenes_20261126_v1'
BASE = AUDITS / 'action_residual_acs_20261019_v1'
SMOKE = AUDITS / 'next_wam_20261022_v1'
ARMS = ('author_terminal',)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8192 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False, prefix=path.name+'.') as tmp:
        json.dump(value, tmp, indent=2, ensure_ascii=False, allow_nan=False)
        tmp.write('\n')
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def immutable(path, value):
    if path.exists():
        assert read(path) == value, f'Frozen artifact changed: {path}'
    else:
        write(path, value)


@lru_cache(None)
def protocol():
    return read(ROOT/'PROTOCOL.json')


@lru_cache(None)
def cases(task):
    return read(ROOT/'CASES.json')['tasks'][task]


def pair_path(task, scene):
    assert task in protocol()['tasks'] and scene in range(protocol()['scenes_per_task'])
    return SOURCE/'pairs'/task/f'{scene:04d}.json'


def existing_pair(task, scene):
    path = pair_path(task, scene)
    if not path.is_file():
        return None
    value = read(path)
    c = cases(task)[len(ARMS)*scene]
    assert (value['task'], value['episode_id']) == (task, scene)
    assert value['manifest_sha256'] == protocol()['source_manifest_sha256']
    assert value['admission'] == 'native_expert_before_any_policy_rollout'
    assert c['seed_interval_start'] <= value['scene_seed'] < c['seed_interval_end_exclusive']
    assert value['instruction'] and isinstance(value['episode_info'], dict)
    assert set(value['hashes']) == {'head_camera','left_camera','right_camera','proprio'}
    assert all(len(h) == 64 for h in value['hashes'].values())
    assert set(value['initial_state']) == {'actors','articulations','native_success_setup'}
    assert all(set(value[k]) == {'python','numpy','torch'} for k in ('setup_rng','rollout_rng'))
    return value


def episode_path(task, case_id):
    return ROOT/'runs'/task/'search/episodes'/f'{case_id:04d}.json'


def job_dir(task, arm=None):
    directory = ROOT/'jobs'/task
    if arm is None:
        return directory
    assert arm in ARMS
    return directory/arm


@lru_cache(None)
def bank():
    return read(ROOT/'SCHEDULES.json')


@lru_cache(None)
def workload(task, arm):
    return bank()['by_task'][task][arm]['workload']


def verify():
    manifest = read(ROOT/'MANIFEST.json')
    for file, checksum in manifest['files'].items():
        assert sha(file) == checksum, file


def load_episode(task, index, *, artifacts=True):
    from receipt import locate
    path, parent_manifest, source_index = locate(task, index, episode_path(task, index))
    if not path.is_file():
        return None
    r = read(path)
    case = cases(task)[index]
    scene, arm = case['scene_id'], case['arm']
    assert r['manifest_sha256'] == sha(parent_manifest)
    assert (r['task'], r['episode_id'], r['case']) == (task, source_index, dict(case, case_id=source_index))
    p = existing_pair(task, scene)
    assert p is not None and p['scene_seed'] == r['scene_seed']
    assert sha(pair_path(task, scene)) == r['pair_sha256']
    assert p['hashes'] == r['initial_observation_sha256']
    assert p['instruction'] == r['instruction'] and r['canonical_scene_id'] == scene
    w = workload(task, arm)
    assert type(r['success']) is bool and r['replans'] == len(r['plans']) > 0
    assert r['total_refreshed_submodules'] == w['refreshed_submodules']*r['replans']
    assert r['total_refreshed_by_kind'] == {k:n*r['replans'] for k,n in w['refreshed_by_kind'].items()}
    for i, plan in enumerate(r['plans']):
        assert plan['plan_index'] == i and plan['arm'] == arm
        assert plan['shadow_extra_submodule_calls'] == 0
        assert all(plan[key] == w[key] for key in w)
    if artifacts:
        assert sha(r['video_path']) == r['video_sha256']
        for file, checksum in r['runtime_files'].items():
            assert sha(file) == checksum
        gates = {(p['warmup_gate_path'],p['warmup_gate_sha256']) for p in r['plans']}
        for file, checksum in gates:
            g=read(file)
            assert sha(file) == checksum and g['passed']
            assert g['arms'][arm]['observed_refreshed_by_kind'] == w['refreshed_by_kind']
    return r
