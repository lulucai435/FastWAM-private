"""Create the paired case list; seal it to the completed 50-task schedule bank."""
import argparse
import ast
import copy
import hashlib
import json
import os
import sys
import types
from unittest.mock import patch

from cohort import ALL_TASKS, LEGACY_TASKS, ROBOTWIN, native_inventory
from common import BASE, ROOT, read, sha, write
from prefix import verify_control_prefix

NATIVE = ROOT.parent.parent / 'cross_task_dynamic_sr_20261125_v1'
ARMS = ['shared50', 'task97']


def immutable(path, data):
    if path.is_file():
        assert read(path) == data, f'Frozen document changed: {path}'
    else:
        write(path, data)


def design():
    source = read(NATIVE / 'PROTOCOL.json')
    old_cases = read(NATIVE / 'CASES.json')['tasks']
    keys = ('tasks', 'legacy_tasks', 'expansion_tasks', 'scenes_per_task', 'method', 'seed', 'H', 'N',
            'replan_steps', 'sigma_shift', 'seed_stride', 'max_seed_candidates', 'task_seed_starts',
            'task_method_timeout_seconds', 'phase_timeout_seconds', 'task_universe', 'domain', 'cohort_rule')
    spec = {key: source[key] for key in keys}
    assert spec['tasks'] == list(ALL_TASKS) and set(spec['legacy_tasks']) == set(LEGACY_TASKS)
    assert spec['scenes_per_task'] == 2
    spec.update(arms=ARMS, maximum_rollouts=200, fixed_calls_per_plan=97,
                primary='Paired task-macro closed-loop success rate on all 50 official tasks',
                secondary='Rescues and regressions vs shared50, realized block calls and inference latency')
    rows = {}
    regions = set()
    for task in spec['tasks']:
        rows[task] = []
        for scene in range(spec['scenes_per_task']):
            reference = next(r for r in old_cases[task] if r['scene_id'] == scene)
            start = spec['task_seed_starts'][task] + scene * spec['seed_stride']
            end = start + spec['max_seed_candidates']
            assert [start, end] == [reference['seed_interval_start'], reference['seed_interval_end_exclusive']]
            regions.add((start, end))
            for offset, arm in enumerate(ARMS):
                index = scene * len(ARMS)
                rows[task].append(dict(task=task, scene_id=scene, case_id=index+offset, arm=arm, name=arm,
                                       pair_index=scene, control_index=index,
                                       seed_interval_start=start, seed_interval_end_exclusive=end))
    ranges = sorted(regions)
    assert len(ranges) == 100 and all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:]))
    immutable(ROOT / 'PROTOCOL.json', spec)
    immutable(ROOT / 'CASES.json', {'tasks': rows})
    return spec


def digest(mask):
    return hashlib.sha256(json.dumps(mask, separators=(',', ':')).encode()).hexdigest()


def check_schedule(schedule):
    mask = schedule['mask']
    assert len(mask) == 10
    assert all(len(row) == 30 and all(type(x) is bool for x in row) for row in mask)
    assert all(row.count(False) >= 1 for row in mask)
    assert not any(mask[0]) and not any(mask[-1]) and not any(mask[1][:3])
    assert sum(row.count(False) for row in mask) == 97
    assert schedule['mask_sha256'] == digest(mask)


def check_routing():
    """CPU test the production mask-to-graph dispatch with distinct and identical schedules."""
    from budget_controller import StaticBudgetController
    from budget_router import Router
    real = next(s for s in read(NATIVE/'SCHEDULES.json')['arms'] if s['calls'] == 97)
    # The historical 97 bank used byte-array hashes; this study seals canonical JSON masks.
    real = dict(mask=real['mask'], mask_sha256=digest(real['mask']))
    check_schedule(real)
    changed = copy.deepcopy(real)
    row = changed['mask'][2]
    a, b = row.index(True), row.index(False)
    row[a], row[b] = row[b], row[a]
    changed['mask_sha256'] = digest(changed['mask'])
    check_schedule(changed)
    fake_runtime = types.SimpleNamespace(
        ActionLoop=lambda model, mask, compiled: digest(mask),
        GraphLoop=lambda signature: (lambda: signature),
    )
    for second in [real, changed]:
        bank = dict(shared50=real, task97=second)
        with patch.dict(os.environ, {'SR_TASK': 'adjust_bottle'}), patch('common.masks', return_value=bank), \
                patch.dict(sys.modules, {'runtime': fake_runtime}):
            router = Router(None)
            router.gate = {'budgets': {arm: {'actual_layer_calls': 97} for arm in ARMS}}
            assert (router.loops['task97'] is router.loops['shared50']) == (second is real)
            for arm in [*ARMS, ARMS[0]]:
                router.reset({'arm': arm})
                router.prepare_decision(0, StaticBudgetController(arm).decide(0))
                assert router() == bank[arm]['mask_sha256'] == router.last['mask_sha256']
                assert router.last['layer_calls'] == 97

    plan = dict(budget=97, mask_sha256='shared', input_sha256='obs', action_sha256='act',
                executed_prefix_action_sha256='executed')
    episode = {'plans': [plan]}
    assert not verify_control_prefix(episode, False, 0, 'shared', 'obs', 'act', 'executed')['executed_prefix_changed']
    assert not verify_control_prefix(episode, False, 0, 'other', 'obs', 'other', 'executed')['executed_prefix_changed']
    assert verify_control_prefix(episode, False, 0, 'other', 'obs', 'other', 'changed')['executed_prefix_changed']
    for args in [('shared', 'obs', 'bad', 'executed'), ('other', 'changed_obs', 'other', 'executed')]:
        try:
            verify_control_prefix(episode, False, 0, *args)
        except AssertionError:
            continue
        raise AssertionError('An invalid common-prefix comparison passed')


def seal(spec):
    path = ROOT.parent/'SCHEDULES.json'
    bank = read(path)
    completion_path = ROOT.parent/'CALIBRATION_COMPLETE.json'
    completion = read(completion_path)
    assert completion['schedules_sha256'] == sha(path)
    assert (completion['states'], completion['episodes'], completion['task_tables'], completion['shared_tables']) == (1200, 400, 50, 1)
    assert bank['cohort_sha256'] == sha(ROOT.parent/'COHORT.json')
    assert bank['inputs_sha256'] == sha(ROOT.parent/'inputs/calibration/INPUTS.json')
    assert set(bank['by_task']) == set(spec['tasks'])
    check_schedule(bank['shared50'])
    for task in spec['tasks']:
        check_schedule(bank['by_task'][task])
    deployment = ROOT/'robotwin_root'
    files = {*ROOT.glob('*.py'), *ROOT.glob('*.sh'), *deployment.glob('script/*.py'),
             ROOT/'PROTOCOL.json', ROOT/'CASES.json', path, completion_path, ROOT.parent/'COHORT.json',
             ROOT.parent/'inputs/calibration/INPUTS.json', NATIVE/'PROTOCOL.json', NATIVE/'CASES.json',
             BASE/'BASE_EXECUTION_MANIFEST.json', BASE/'source_manifest.json',
             (deployment/'policy/fastwam_policy/deploy_policy.py').resolve()}
    for subdir, pattern in [('envs','*.py'), ('description/task_instruction','*.json'),
                            ('description/utils','*.py'), ('task_config','*.yml')]:
        files.update((ROBOTWIN/subdir).rglob(pattern))
    for p in files:
        if p.suffix == '.py':
            ast.parse(p.read_text(), filename=str(p))
    immutable(ROOT/'MANIFEST.json', dict(files={str(p): sha(p) for p in sorted(files)},
                                        scope='paired shared50 and task97; 100 native scenes, 200 rollouts'))
    print('SEALED', sha(ROOT/'MANIFEST.json'), 'schedule_bank', sha(path), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true', help='CPU design and routing validation before calibration')
    args = parser.parse_args()
    spec = design()
    inventory = native_inventory()
    check_routing()
    print('DESIGN_AND_ROUTING_OK', inventory, len(spec['tasks']), 'tasks, 100 scene pairs, 200 rollouts', flush=True)
    if not args.preflight:
        seal(spec)
