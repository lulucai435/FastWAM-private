"""Freeze the two fixed-97 arms and check their existing 500-scene cohort."""
import fcntl
import hashlib
import json
from common import ROOT, SOURCE, cases, read, sha, verify, write


def immutable(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Conflicting frozen inputs at {path}')
    else:
        write(path, value)


def prepare():
    design = read(SOURCE / 'PROTOCOL.json')
    assert len(set(design['tasks'])) == 50 and design['arms'] == ['shared50', 'task97']
    assert design['fixed_calls_per_plan'] == 97 and design['scenes_per_task'] == 10
    assert design['maximum_rollouts'] == 1000
    immutable(ROOT / 'PROTOCOL.json', dict(design,
              second_step_mandatory_prefix_layers=0,
              source_manifest_sha256=sha(SOURCE / 'MANIFEST.json'),
              canonical_pair_directory='../acs50_10scenes_20261126_v1/pairs'))
    assert sha(ROOT / 'CASES.json') == sha(SOURCE / 'CASES.json')
    bank = read(ROOT / 'SCHEDULES.json')
    flags = bank['constraints']
    assert flags['total_calls'] == 97 and flags['prefix_layers'] == 0
    assert flags['terminal_anchor'] is True and flags['require_step_coverage'] is True
    assert set(bank['by_task']) == set(design['tasks'])
    for entry in [bank['shared50'], *bank['by_task'].values()]:
        mask = entry['mask']
        assert len(mask) == 10 and all(len(row) == 30 for row in mask)
        assert all(type(skip) is bool for row in mask for skip in row)
        assert sum(row.count(False) for row in mask) == 97
        assert not any(mask[0] + mask[-1]) and all(False in row for row in mask)
        assert entry['prefix_layers'] == 0 and entry['optimal_within_solver_tolerances']
        assert hashlib.sha256(json.dumps(mask, separators=(',', ':')).encode()).hexdigest() == entry['mask_sha256']
    assert [i + 1 for i, skip in enumerate(bank['shared50']['mask'][1]) if not skip] == [21]
    for task in design['tasks']:
        declared = cases(task)
        for i, case in enumerate(declared):
            assert (case['task'], case['case_id'], case['scene_id'], case['arm']) == (
                task, i, i // 2, design['arms'][i % 2])
        assert len(declared) == 20
    names = ['prepare.py', 'common.py', 'run_task.sh', 'runner.py', 'runtime_env.sh',
             'analyze.py', 'budget_router.py', 'budget_controller.py', 'native_recovery.py',
             'cohort.py', 'prefix.py', 'sr_adapter.py', 'scene_admission.py',
             'robotwin_root/script/eval_policy.py', 'robotwin_root/script/test_render.py',
             'SCHEDULES.json', 'PROTOCOL.json', 'CASES.json',
             '../acs50_10scenes_20261126_v1/MANIFEST.json']
    immutable(ROOT / 'MANIFEST.json', dict(
        scope='50 tasks x 10 replayed canonical scenes x 2 no-prefix ACS97 arms',
        files={name: sha(ROOT / name) for name in names}))
    verify()
    print('FROZEN_NO_PREFIX_97', sha(ROOT / 'MANIFEST.json'), flush=True)


if __name__ == '__main__':
    (ROOT / 'jobs').mkdir(exist_ok=True)
    with (ROOT / 'jobs/prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare()
