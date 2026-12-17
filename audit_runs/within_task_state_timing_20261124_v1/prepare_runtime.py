"""Set up the local harness and pin the prospective runtime before admission."""
from common import ROOT, PARENT, cases, execution_order, read, sha, write
from setup_robotwin import main as materialize_harness


def main():
    manifest_path = ROOT / 'MANIFEST.json'
    if manifest_path.exists():
        raise RuntimeError('Experiment has already been sealed')
    materialize_harness()
    design = read(ROOT / 'SCENE_DESIGN.json')
    inherited = read(PARENT / 'PROTOCOL.json')
    inherited.pop('fixed_plan_index0')
    inherited.update(design)
    count = len(design['tasks']) * design['scenes_per_task'] * len(design['arms'])
    inherited.update(seed_start=min(design['task_seed_starts'].values()), maximum_rollouts=count,
                     decision='Frozen acquire rule or single other-scene time preset, all first plans 97',
                     design='12 independent near/far/middle scenes per task and 3 paired arms',
                     estimand='Within-task SR, harm, rescue and rollout time of state versus same-task donor timing',
                     task_method_timeout_seconds=86400, phase_timeout_seconds=259200)
    write(ROOT / 'PROTOCOL.json', inherited)
    for task in design['tasks']:
        specs = cases(task)
        order = execution_order(design['scenes_per_task'])
        assert sorted(order) == list(range(len(specs)))
        assert all(specs[i]['case_id'] == i for i in order)
        assert all(specs[i]['arm'] == 'fixed97' for i in order[:design['scenes_per_task']])
        donors = [c['donor_scene_id'] for c in specs if c['arm']=='yoked_once']
        assert sorted(donors) == list(range(design['scenes_per_task']))
        assert all(scene != donor for scene, donor in enumerate(donors))
    files = dict(read(PARENT / 'MANIFEST.json')['files'])
    files[str(PARENT / 'MANIFEST.json')] = sha(PARENT / 'MANIFEST.json')
    for filename in ('stage_controller.py', 'stage_observer.py', 'SCHEDULES.json', 'scene_perturbation.py', 'scene_admission.py'):
        assert (ROOT / filename).read_bytes() == (PARENT / filename).read_bytes(), filename
    for path, expected in files.items():
        assert sha(path) == expected, path
    paths = [*ROOT.glob('*.py'), *ROOT.glob('*.json'), *ROOT.glob('*.sh'),
             ROOT/'robotwin_root/script/eval_policy.py', ROOT/'robotwin_root/script/test_render.py']
    for path in paths:
        files[str(path.resolve())] = sha(path)
    write(manifest_path, dict(files=files, maximum_rollouts=count, parameters_frozen_before_admission=True,
                              policy_outcome_used_for_selection=False,
                              yoke='Same-task derangement fixed before simulation; read only first eligible fixed97 index',
                              execution_order='All baselines per task, then alternating acquire/yoked first by scene parity'))
    print('SEALED', sha(manifest_path), count, flush=True)


if __name__ == '__main__':
    main()
