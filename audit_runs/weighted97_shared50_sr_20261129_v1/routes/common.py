"""Scene identities, selection rules, and resumable receipts for the joint ACS run."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

ROUTES = Path(__file__).resolve().parent
ROOT = ROUTES.parent
AUDITS = ROOT.parent
SOURCE = AUDITS/'acs50_10scenes_20261126_v1'
NOPREFIX = AUDITS/'acs50_noprefix_10scenes_20261126_v1'
BASE = AUDITS/'action_residual_acs_20261019_v1'
SMOKE = AUDITS/'next_wam_20261022_v1'
BAC = AUDITS/'bac50_10scenes_20261126_v1'
BANK_FILE = ROOT/'bank/SCHEDULES.json'
BUDGETS = {'stage_budget': (70, 97, 150), 'first165': (97, 165), 'fixed165': (165,),
           'shared97': (97,), 'task97': (97,), 'weighted97': (97,)}
ARMS = tuple(BUDGETS)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False, prefix=path.name+'.') as out:
        json.dump(value, out, allow_nan=False, ensure_ascii=False)
        out.write('\n')
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, path)


@lru_cache(None)
def protocol():
    return read(SOURCE/'PROTOCOL.json')


@lru_cache(None)
def source_manifest():
    return sha(SOURCE/'MANIFEST.json')


@lru_cache(None)
def cases(task):
    arm = os.environ['SR_ARM']
    assert arm in ARMS and task in protocol()['tasks']
    return [dict(arm=arm, task=task, scene_id=i, case_id=i) for i in range(10)]


def pair_path(task, scene):
    assert task in protocol()['tasks'] and scene in range(10)
    return SOURCE/'pairs'/task/f'{scene:04d}.json'


def existing_pair(task, scene):
    path = pair_path(task, scene)
    if not path.is_file():
        return None
    pair = read(path)
    assert (pair['task'], pair['episode_id'], pair['manifest_sha256']) == (task, scene, source_manifest())
    assert pair['admission'] == 'native_expert_before_any_policy_rollout'
    assert pair['instruction'] and set(pair['hashes']) == {'head_camera','left_camera','right_camera','proprio'}
    intervals = read(SOURCE/'CASES.json')['tasks'][task]
    c = intervals[2*scene]
    assert c['scene_id'] == scene and c['seed_interval_start'] <= pair['scene_seed'] < c['seed_interval_end_exclusive']
    return pair


def outdir(arm, task):
    assert arm in ARMS and task in protocol()['tasks']
    return ROOT/'runs'/arm/task


@lru_cache(None)
def bank(task, arm):
    assert arm in ARMS and task in protocol()['tasks']
    shared = read(BANK_FILE)
    assert shared['constraints']['prefix_layers'] == 0
    old = read(NOPREFIX/'SCHEDULES.json')
    assert arm == 'weighted97' and shared['comparison']['original_mask'] == old['shared50']['mask_sha256']
    assert shared['by_budget']['97']['step_weights'] != [1.] * 10
    entries = {}
    for budget in BUDGETS[arm]:
        row = old['by_task'][task] if arm == 'task97' else shared['by_budget'][str(budget)]
        mask = row['mask']
        assert len(mask) == 10 and all(len(step) == 30 and all(type(x) is bool for x in step) for step in mask)
        counts = [step.count(False) for step in mask]
        assert counts == row['calls_per_step'] and sum(counts) == budget
        assert counts[0] == counts[-1] == 30 and min(counts) >= 1 and row['prefix_layers'] == 0
        assert hashlib.sha256(json.dumps(mask, separators=(',', ':')).encode()).hexdigest() == row['mask_sha256']
        entries[budget] = row
    return entries


def fixed_budget(arm, index):
    if arm == 'first165':
        return 165 if index == 0 else 97
    if arm == 'fixed165':
        return 165
    if arm in ('shared97', 'task97', 'weighted97'):
        return 97
    raise ValueError(arm)


def check_decision(arm, index, decision, high_count):
    assert decision['arm'] == arm and decision['plan_index'] == index
    budget = decision['budget']
    assert type(budget) is int and budget in BUDGETS[arm]
    if arm == 'stage_budget':
        assert index > 0 or budget == 97
        assert budget == 97 or decision['state_known'] is True
        assert decision['upgrade_count'] == high_count + int(budget == 150) <= 3
    else:
        assert budget == fixed_budget(arm, index)


def reuse_reference(arm, task, scene):
    marker = ROOT/'reuse'/arm/task/f'{scene:04d}.json'
    if not marker.is_file():
        return None
    assert arm in ('task97', 'shared97')
    ref = read(marker)
    source = Path(ref['source'])
    assert source.is_relative_to(NOPREFIX/'runs') and sha(source) == ref['source_sha256']
    r = read(source)
    pair_sha = sha(pair_path(task, scene))
    assert (r['task'],r['canonical_scene_id']) == (task,scene)
    assert r['case']['arm'] == ('shared50' if arm == 'shared97' else arm)
    assert r['pair_sha256'] == ref['pair_sha256'] == pair_sha
    assert r['plans'] and r['replans'] == len(r['plans'])
    assert ref['mask_sha256'] == bank(task, arm)[97]['mask_sha256']
    assert all(p['budget'] == p['layer_calls'] == 97 and p['mask_sha256'] == ref['mask_sha256'] for p in r['plans'])
    return r


@lru_cache(maxsize=256)
def vetted_artifact(file, digest):
    path = Path(file)
    assert sha(path) == digest, path
    return read(path)


def load_episode(task, index):
    arm = os.environ['SR_ARM']
    path = outdir(arm,task)/'episodes'/f'{index:04d}.json'
    if not path.is_file():
        return reuse_reference(arm, task, index)
    r = read(path)
    pair = existing_pair(task,index)
    assert pair and (r['task'],r['canonical_scene_id'],r['arm']) == (task,index,arm)
    assert r['pair_sha256'] == sha(pair_path(task,index)) and r['scene_seed'] == pair['scene_seed']
    assert r['schedules_sha256'] == sha(BANK_FILE)
    assert type(r['success']) is bool and r['replans'] == len(r['plans']) > 0
    assert r['backend'] in ('compiled_graph','same_mask_eager')
    assert r['numerical_fallback'] is (r['backend'] == 'same_mask_eager')
    assert sha(r['video_path']) == r['video_sha256']
    plans = r['plans']
    high_count = 0
    for i, p in enumerate(plans):
        b = p['budget']
        check_decision(arm,i,p['decision'],high_count)
        high_count += int(b == 150)
        assert p['planning_index'] == i and b == p['decision']['budget'] == p['layer_calls']
        assert p['shadow_extra_layer_calls'] == 0
        assert p['mask_sha256'] == bank(task,arm)[b]['mask_sha256']
        gate = vetted_artifact(p['warmup_gate_path'],p['warmup_gate_sha256'])
        assert p['backend'] == gate['backend'] == r['backend']
        assert gate['passed'] and gate['scene'] == index and gate['pair_sha256'] == r['pair_sha256']
        assert gate['compiled_gate_passed'] is (not r['numerical_fallback'])
        assert gate['numerical_fallback'] is r['numerical_fallback']
        assert (gate['rmse_limit'],gate['peak_limit']) == (.02,.25)
        assert set(gate['budgets']) == {str(v) for v in BUDGETS[arm]}
        assert gate['compiled_gate_passed'] == all(
            row['rmse'] <= .02 and row['max_abs'] <= .25 for row in gate['budgets'].values())
        assert gate['budgets'][str(b)]['actual_layer_calls'] == b
        assert gate['budgets'][str(b)]['mask_sha256'] == p['mask_sha256']
    assert r['total_layer_calls'] == sum(p['budget'] for p in plans)
    for file, digest in r['runtime_files'].items():
        runtime = vetted_artifact(file,digest)
        assert runtime['arm'] == arm and runtime['schedules_sha256'] == r['schedules_sha256']
    return r
