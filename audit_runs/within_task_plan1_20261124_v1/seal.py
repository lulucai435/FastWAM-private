"""Pin the current program and the historical 24 admitted scenes before any rollout."""
from common import ROOT, PARENT, cases, protocol, read, write, sha, canonical_pair, load_control_episode, pair_path


def main():
    target = ROOT / 'MANIFEST.json'
    if target.exists():
        raise RuntimeError('Experiment already sealed')
    previous = read(PARENT / 'MANIFEST.json')
    complete = read(PARENT / 'jobs/COMPLETE.json')
    assert complete['rollouts'] == 72 and complete['manifest_sha256'] == sha(PARENT / 'MANIFEST.json')
    files = dict(previous['files'])
    sources = [PARENT / 'MANIFEST.json', PARENT / 'results/RESULTS.json', PARENT / 'jobs/COMPLETE.json']
    assert sha(sources[1]) == complete['result_sha256']
    for key in ('scene_perturbation.py', 'stage_observer.py', 'SCHEDULES.json'):
        assert sha(PARENT / key) == sha(ROOT / key)
    count = 0
    for task in protocol()['tasks']:
        assert len(cases(task)) == 12
        for spec in cases(task):
            i = spec['case_id']
            p = canonical_pair(task, i)
            r = load_control_episode(task, i)
            assert i == spec['scene_id'] and spec['control_index'] == 3*i
            assert p['scene_seed'] == r['scene_seed'] and r['pair_sha256'] == sha(pair_path(task,i))
            assert all(z['budget'] == z['layer_calls'] == 97 for z in r['plans'])
            sources.append(pair_path(task,i))
            for arm in range(3):
                sources.append(PARENT/'runs'/task/'search/episodes'/f'{3*i+arm:04d}.json')
            count += 1
    assert count == protocol()['maximum_rollouts'] == 24
    for name in ('common.py','sr_adapter.py','stage_observer.py','position_controller.py',
                 'budget_router.py','scene_perturbation.py','runner.py','setup_robotwin.py',
                 'worker.sh','runtime_env.sh','launch_local.py','analyze.py','seal.py',
                 'CASES.json','SCHEDULES.json','PROTOCOL.json',
                 'robotwin_root/script/eval_policy.py','robotwin_root/script/test_render.py'):
        sources.append(ROOT/name)
    for path in sources:
        files[str(path)] = sha(path)
    for path, expected in files.items():
        assert sha(path) == expected, path
    write(target, dict(files=files, maximum_rollouts=24, paired_study=PARENT.name,
                       plan1_blocks=165, later_plan_blocks=97, maximum_high_uses=1,
                       scene_selection='all 24 pre-existing canonical pairs in task/scene order'))
    print('SEALED', sha(target), flush=True)


if __name__ == '__main__':
    main()
