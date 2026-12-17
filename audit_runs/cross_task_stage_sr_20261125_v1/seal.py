"""Validate the native physical-stage extension before worker submission."""
import ast
from collections import Counter
from pathlib import Path
import numpy as np
from cohort import ROBOTWIN, native_inventory
from common import ROOT, cases, execution_order, masks, protocol, read, sha, write
from phase_controller import PhaseController
from stage_tasks import SUPPORTED_TASKS

MAIN = ROOT.parent/'cross_task_dynamic_sr_20261125_v1'
PILOT = ROOT.parent/'sim_subtask_budget_20261125_v1'
ORIGINAL = ROOT.parent/'within_task_state_timing_20261124_v1'


def main():
    design = protocol()
    assert set(SUPPORTED_TASKS)==set(design['tasks'])
    assert sorted(t for members in design['shards'].values() for t in members)==sorted(SUPPORTED_TASKS)
    assert sha(ROOT/'phase_controller.py')==sha(PILOT/'phase_controller.py')
    assert sha(ROOT/'stage_controller.py')==sha(PILOT/'stage_controller.py')
    assert sha(ROOT/'SCHEDULES.json')==sha(MAIN/'SCHEDULES.json')
    parent=read(MAIN/'CASES.json')['tasks']
    for t in SUPPORTED_TASKS:
        for i,r in enumerate(cases(t)):
            scene=i//2
            older=parent[t][scene*3]
            assert r['arm']==design['arms'][i%2] and r['case_id']==i and r['control_index']==2*scene
            assert r['scene_id']==scene and r['seed_interval_start']==older['seed_interval_start']
        assert sorted(execution_order(2))==list(range(4))
    for budget,r in masks().items():
        mask=np.asarray(r['mask'],dtype=bool)
        assert mask.shape==(10,30) and (~mask).sum()==budget
    for task in ('handover_block','hanging_mug'):
        trace=read(ORIGINAL/'runs'/task/'search/episodes/0000.json')['plans']
        ctrl=PhaseController('stage_budget')
        counts=Counter(ctrl.decide(p['stage_observation'],i)['budget'] for i,p in enumerate(trace))
        assert counts[150]<=3 and set(counts)=={70,97,150}
    native_inventory()
    files={*ROOT.glob('*.py'),*ROOT.glob('*.sh'),*ROOT.glob('robotwin_root/script/*.py'),*ROOT.glob('jobs/*/plan.json'),
           ROOT/'jobs/RESOURCE_TEMPLATE.json',ROOT/'CASES.json',ROOT/'PROTOCOL.json',ROOT/'SCHEDULES.json',
           MAIN/'MANIFEST.json',PILOT/'MANIFEST.json',
           (ROOT/'robotwin_root/policy/fastwam_policy/deploy_policy.py').resolve()}
    for subdir,pattern in [('envs','*.py'),('description/task_instruction','*.json'),('description/utils','*.py'),('task_config','*.yml')]:
        files.update((ROBOTWIN/subdir).rglob(pattern))
    for path in files:
        if path.suffix=='.py':
            ast.parse(path.read_text(),filename=str(path))
    assert len(list(ROOT.glob('jobs/*/plan.json')))==2
    manifest=dict(files={str(p):sha(p) for p in sorted(files)},scope='paired native physical-stage closed-loop SR')
    dest=ROOT/'MANIFEST.json'
    if dest.exists():
        assert read(dest)==manifest
    else:
        write(dest,manifest)
    print('NATIVE_STAGE_PREFLIGHT',len(SUPPORTED_TASKS),design['maximum_rollouts'],sha(dest))


if __name__=='__main__':
    main()
