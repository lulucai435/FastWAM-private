"""Freeze all rules, position bands and code before admission or policy outcomes."""
from common import ROOT, PARENT, read, write, sha, protocol, cases


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Never reseal a started experiment'
    files = dict(read(PARENT / 'MANIFEST.json')['files'])
    for path, digest in files.items():
        assert sha(path) == digest, path
    files[str(PARENT / 'MANIFEST.json')] = sha(PARENT / 'MANIFEST.json')
    for name in ['stage_controller.py', 'stage_observer.py', 'SCHEDULES.json']:
        assert (ROOT / name).read_bytes() == (PARENT / name).read_bytes(), name
    assert protocol()['arms'] == ['fixed97', 'acquire_once', 'fixed_plan4_once']
    assert sum(len(cases(t)) for t in protocol()['tasks']) == protocol()['maximum_rollouts'] == 36
    for task in protocol()['tasks']:
        for scene in range(protocol()['scenes_per_task']):
            group = cases(task)[scene * 3:scene * 3 + 3]
            assert len(group) == 3 and all(c['perturbation'] == group[0]['perturbation'] for c in group)
    paths = [*ROOT.glob('*.py'), *ROOT.glob('*.json'), *ROOT.glob('*.sh'), *ROOT.glob('*.md'),
             ROOT / 'robotwin_root/script/eval_policy.py', ROOT / 'robotwin_root/script/test_render.py']
    for p in paths:
        assert p.is_file(), p
        files[str(p.resolve())] = sha(p)
    write(ROOT / 'MANIFEST.json', dict(files=files, maximum_rollouts=36,
        parameters_frozen_before_admission=True, policy_outcome_used_for_selection=False,
        canonical_pair_policy='First expert-admissible candidate in each fixed seed interval; immutable after creation',
        estimand='Frozen state trigger versus fixed fourth plan on new native position bands; actual stage timing measured'))
    print('SEALED', sha(ROOT / 'MANIFEST.json'), len(files), flush=True)


if __name__ == '__main__':
    main()
