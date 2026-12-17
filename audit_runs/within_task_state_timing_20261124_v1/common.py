"""Frozen specifications and paired results for the native position-band study."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'
SMOKE = ROOT.parent / 'next_wam_20261022_v1'
PARENT = ROOT.parent / 'stage_timing_shift_20261118_v1'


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
    return ROOT / 'pairs' / task / f"{case(task, index)['scene_id']:04d}.json"


def episode_path(task, method, index):
    assert method == 'search'
    return ROOT / 'runs' / task / method / 'episodes' / f'{index:04d}.json'


def canonical_pair(task, index):
    path = pair_path(task, index)
    if not path.exists():
        return None
    p = read(path)
    c = case(task, index)
    assert p['manifest_sha256'] == sha(ROOT / 'MANIFEST.json')
    assert p['task'] == task and p['episode_id'] == c['scene_id']
    assert c['seed_interval_start'] <= p['scene_seed'] < c['seed_interval_end_exclusive']
    assert p['perturbation'] == c['perturbation']
    return p


@lru_cache(None)
def masks():
    return {a['calls']: a for a in read(ROOT / 'SCHEDULES.json')['arms']}


def metadata(method):
    assert method == 'search'
    return dict(method=method, schedules_sha256=sha(ROOT / 'SCHEDULES.json'),
                retrospective_search=False,
                controller='frozen_acquire_or_same_task_donor_time_or_fixed97',
                decision_input='current_and_past_state_for_acquire; donor_plan_index_only_for_yoked',
                selection='predeclared_native_xy_bands_and_native_expert_admission_only',
                cohort='24 new canonical scenes; within-task state versus donor timing')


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
    assert budgets[0] == 97 and budgets.count(165) <= 1 and set(budgets) <= {97, 165}
    if c['arm'] == 'fixed97':
        assert set(budgets) == {97}
    if c['arm'] == 'yoked_once':
        scheduled = scheduled_index0(task, c)
        assert r['scheduled_index0'] == scheduled and r['donor_scene_id'] == c['donor_scene_id']
        assert budgets == [165 if i == scheduled else 97 for i in range(len(budgets))]
    elif c['arm'] == 'acquire_once':
        baseline = read(episode_path(task, 'search', c['control_index']))
        assert r['trigger_plan'] == first_acquire_index0(baseline)
    assert r['total_layer_calls'] == sum(p['layer_calls'] for p in r['plans']) == sum(budgets)
    assert r['high_plans'] == budgets.count(165)
    assert r['trigger_plan'] == next((i for i, b in enumerate(budgets) if b == 165), None)
    for i, p in enumerate(r['plans']):
        assert p['planning_index'] == i
        assert p['layer_calls'] == p['budget'] and p['shadow_extra_layer_calls'] == 0
        assert p['mask_sha256'] == masks()[p['budget']]['mask_sha256']
    for file, digest in r['runtime_files'].items():
        assert sha(file) == digest
    for file, digest in {p['warmup_gate_path']: p['warmup_gate_sha256'] for p in r['plans']}.items():
        assert sha(file) == digest and read(file)['passed']
    return r


def verify():
    for path, digest in read(ROOT / 'MANIFEST.json')['files'].items():
        assert sha(path) == digest, path
    print('MANIFEST_VERIFIED', flush=True)


def first_acquire_index0(baseline):
    """Read the first frozen rule hit on the fixed97 path before a branch can diverge."""
    assert baseline['case']['arm'] == 'fixed97'
    return next((plan['planning_index'] for plan in baseline['plans']
                 if plan['decision']['eligible']['acquire_once']), None)


def scheduled_index0(task, spec):
    if spec['arm'] != 'yoked_once':
        return None
    donor = spec['donor_scene_id']
    assert donor != spec['scene_id'] and 0 <= donor < protocol()['scenes_per_task']
    baseline = read(episode_path(task, 'search', 3 * donor))
    assert baseline['task'] == task and baseline['canonical_scene_id'] == donor
    assert baseline['manifest_sha256'] == sha(ROOT / 'MANIFEST.json')
    return first_acquire_index0(baseline)


def execution_order(scene_count):
    """Complete all fixed97 donor traces before alternating intervention order."""
    baselines = [3 * scene for scene in range(scene_count)]
    interventions = []
    for scene in range(scene_count):
        offsets = (1, 2) if scene % 2 == 0 else (2, 1)
        interventions.extend(3 * scene + arm for arm in offsets)
    return baselines + interventions
