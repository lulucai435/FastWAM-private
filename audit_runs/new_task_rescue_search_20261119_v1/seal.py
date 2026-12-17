"""Freeze a finite search before any new intervention outcomes are observed."""
from common import ROOT, PARENT, protocol, cases, read, write, sha, load_source_episode


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Do not reseal a started search'
    complete = read(PARENT / 'jobs/COMPLETE.json')
    assert complete['status'] == 'complete' and complete['rollouts'] == 16
    assert complete['result_sha256'] == sha(PARENT / 'results/RESULTS.json')
    files = dict(read(PARENT / 'MANIFEST.json')['files'])
    for path, digest in files.items():
        assert sha(path) == digest, path
    for p in [PARENT / 'MANIFEST.json', PARENT / 'jobs/COMPLETE.json', PARENT / 'results/RESULTS.json']:
        files[str(p)] = sha(p)
    for p, digest in read(ROOT / 'CASES.json')['source_files'].items():
        assert sha(p) == digest
        files[p] = digest
    for name in ['SCHEDULES.json', 'task_observer.py', 'event_summary.py']:
        assert (ROOT / name).read_bytes() == (PARENT / name).read_bytes(), name
    assert sum(len(cases(t)) for t in protocol()['tasks']) == protocol()['maximum_rollouts'] == 24
    for task in protocol()['tasks']:
        for i, spec in enumerate(cases(task)):
            assert spec['case_id'] == i and spec['kind'] == 'window'
            assert len({(c['start'], c['width']) for c in cases(task)}) == len(cases(task))
        load_source_episode(task, 0, 'source_control')
        load_source_episode(task, 0, 'source_high')
    for p in [*ROOT.glob('*.py'), *ROOT.glob('*.json'), *ROOT.glob('*.sh'), *ROOT.glob('*.md'),
              ROOT / 'robotwin_root/script/eval_policy.py', ROOT / 'robotwin_root/script/test_render.py']:
        assert p.is_file(), p
        files[str(p.resolve())] = sha(p)
    write(ROOT / 'MANIFEST.json', dict(files=files, maximum_rollouts=24,
        predeclared_finite_window_search=True, selected_independent_scenes=2,
        retrospective_scene_selection=True, all_windows_run_even_after_success=True,
        old_controls_reused_with_exact_intervention_prefix_check=True))
    print('SEALED', sha(ROOT / 'MANIFEST.json'), len(files), flush=True)


if __name__ == '__main__':
    main()
