"""Frozen specifications and paired results for the native position-band study."""
import hashlib
import json
import os
from tempfile import NamedTemporaryFile
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'acs50_10scenes_20261126_v1'
LEGACY = ROOT.parent / 'cross_task_dynamic_sr_20261125_v1'
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'
SMOKE = ROOT.parent / 'next_wam_20261022_v1'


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
    with NamedTemporaryFile(mode='w', dir=path.parent, prefix='.' + path.name + '.', delete=False) as f:
        tmp = Path(f.name)
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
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
    return index // len(protocol()['arms'])


def canonical_scene_id(index):
    return case(os.environ['SR_TASK'], index)['scene_id']


def pair_path(task, index):
    return SOURCE / 'pairs' / task / f"{case(task, index)['scene_id']:04d}.json"


def episode_path(task, method, index):
    assert method == 'search'
    return ROOT / 'runs' / task / method / 'episodes' / f'{index:04d}.json'


def canonical_pair(task, index):
    path = pair_path(task, index)
    if not path.is_file():
        raise FileNotFoundError(f'Canonical ACS source has not published {path}')
    p = read(path)
    c = case(task, index)
    assert p['manifest_sha256'] == sha(SOURCE/'MANIFEST.json')
    assert p['task'] == task and p['episode_id'] == c['scene_id']
    assert c['seed_interval_start'] <= p['scene_seed'] < c['seed_interval_end_exclusive']
    assert p['admission'] == 'native_expert_before_any_policy_rollout'
    return p


@lru_cache(None)
def masks():
    return {a['calls']: a for a in read(ROOT / 'SCHEDULES.json')['arms']}


def metadata(method):
    assert method == 'search'
    return dict(method=method, schedules_sha256=sha(ROOT / 'SCHEDULES.json'),
                retrospective_search=False,

                controller='fixed97_or_frozen_action_and_rgb_heads',
                decision_input='see logged arm and plan selector inputs',
                cohort='all_official_robotwin_tasks_with_paired_new_seeds')


def load_control_episode(task, index):
    return load_episode(task, 'search', case(task, index)['control_index'])


def load_episode(task, method, index):
    path = episode_path(task, method, index)
    if not path.exists():
        return None
    r, c = read(path), case(task, index)
    assert r['manifest_sha256'] == sha(ROOT / 'MANIFEST.json')
    assert (r['task'], r['episode_id'], r['case']) == (task, index, c)
    assert r['canonical_scene_id'] == c['scene_id']
    pair = canonical_pair(task, index)
    assert pair is not None and r['scene_seed'] == pair['scene_seed']
    assert r['pair_sha256'] == sha(pair_path(task, index))
    assert sha(r['video_path']) == r['video_sha256']
    assert r['replans'] == len(r['plans']) > 0
    budgets = [p['budget'] for p in r['plans']]

    assert budgets[0] == 97 and set(budgets) <= {70, 97, 150}
    if c['arm'] == 'fixed97':
        assert set(budgets) == {97}
    assert r['total_layer_calls'] == sum(p['layer_calls'] for p in r['plans']) == sum(budgets)
    assert r['high_plans'] == budgets.count(150) <= 3
    assert r['trigger_plan'] == next((i for i, b in enumerate(budgets) if b == 150), None)
    for i, p in enumerate(r['plans']):
        assert p['planning_index'] == i
        assert p['layer_calls'] == p['budget'] and p['shadow_extra_layer_calls'] == 0
        assert p['mask_sha256'] == masks()[p['budget']]['mask_sha256']
    for file, digest in r['runtime_files'].items():
        assert sha(file) == digest
    for file, digest in {p['warmup_gate_path']: p['warmup_gate_sha256'] for p in r['plans']}.items():
        assert sha(file) == digest and read(file)['passed']
    return r


def job_dir(task):
    assert task in protocol()['tasks']
    return ROOT/'jobs'/task


def verify():
    for path, digest in read(ROOT / 'MANIFEST.json')['files'].items():
        assert sha(path) == digest, path
    print('MANIFEST_VERIFIED', flush=True)


def execution_order(scene_count):
    order = []
    for index in range(scene_count):
        offsets = (1, 2)
        rotation = index % len(offsets)
        order.extend(3 * index + offset for offset in (0, *offsets[rotation:], *offsets[:rotation]))
    return order
