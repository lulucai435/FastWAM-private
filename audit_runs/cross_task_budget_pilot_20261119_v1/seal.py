"""Freeze new-task choices and static transfer settings before any rollout."""
from common import ROOT, PARENT, protocol, cases, read, write, sha


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Do not reseal a started study'
    files = dict(read(PARENT / 'MANIFEST.json')['files'])
    for path, digest in files.items():
        assert sha(path) == digest, path
    files[str(PARENT / 'MANIFEST.json')] = sha(PARENT / 'MANIFEST.json')
    old_tasks = ROOT.parent / 'corrected_budget_sr_20261109_v1/TASKS.json'
    files[str(old_tasks)] = sha(old_tasks)
    assert not set(protocol()['tasks']) & {row['official_task_name'] for row in read(old_tasks)}
    assert (ROOT / 'SCHEDULES.json').read_bytes() == (PARENT / 'SCHEDULES.json').read_bytes()
    assert protocol()['arms'] == ['fixed97', 'fixed165']
    assert sum(len(cases(t)) for t in protocol()['tasks']) == protocol()['maximum_rollouts'] == 16
    paths = [*ROOT.glob('*.py'), *ROOT.glob('*.json'), *ROOT.glob('*.sh'), *ROOT.glob('*.md'),
             ROOT / 'robotwin_root/script/eval_policy.py', ROOT / 'robotwin_root/script/test_render.py']
    for p in paths:
        assert p.is_file(), p
        files[str(p.resolve())] = sha(p)
    write(ROOT / 'MANIFEST.json', dict(files=files, maximum_rollouts=16,
        parameters_frozen_before_admission=True, policy_outcome_used_for_selection=False,
        no_task_specific_schedule_search=True,
        interpretation='Fixed97/fixed165 transfer and event collection on 4 tasks outside prior12; not dynamic budget evaluation'))
    print('SEALED', sha(ROOT / 'MANIFEST.json'), len(files), flush=True)


if __name__ == '__main__':
    main()
