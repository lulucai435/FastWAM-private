"""Verify and pin the broad task set, independent scenarios, and unchanged selectors."""
import argparse
import ast
from pathlib import Path

import numpy as np
from cohort import ALL_TASKS, LEGACY_TASKS, PRIOR_PILOT_TASKS, ROBOTWIN, LEGACY_ROSTER, PILOT_ROSTER, NATIVE_LIMITS, native_inventory
from common import BASE, ROOT, cases, execution_order, masks, protocol, read, sha, write
from learned_controller import LearnedController

SOURCE = ROOT.parent/'phase_budget_closed_loop_20261125_v1'
OFFLINE = ROOT.parent/'rgb_action_phase_20261125_v1'


def validate_inputs():
    design = protocol()
    assert sorted(design['tasks'])==sorted(ALL_TASKS)
    assert sorted(design['legacy_tasks'])==sorted(LEGACY_TASKS)
    assert sorted(design['prior_four_task_static_pilot'])==sorted(PRIOR_PILOT_TASKS)
    shards = [t for members in design['shards'].values() for t in members]
    assert sorted(shards)==sorted(ALL_TASKS)
    regions = []
    for task in ALL_TASKS:
        for pos in range(2):
            start = design['task_seed_starts'][task]+design['seed_stride']*pos
            by_arm = {r['arm']:r for r in cases(task) if r['scene_id']==pos}
            assert set(by_arm)==set(design['arms'])
            assert all(r['control_index']==3*pos and r['seed_interval_start']==start and
                       r['seed_interval_end_exclusive']==start+100 for r in by_arm.values())
            order = [i for i in execution_order(2) if i//3==pos]
            assert sorted(order)==list(range(3*pos,3*pos+3)) and order[0]==3*pos
            regions.append((start,start+100))
    regions.sort()
    assert len(regions)==100 and all(a[1]<=b[0] for a,b in zip(regions,regions[1:]))
    for _,seed in read(ROOT/'SELECTORS.json')['train_scene_seeds']:
        assert not any(low<=seed<high for low,high in regions)
    for asset in ('SELECTORS.json','SCHEDULES.json','learned_controller.py','phase_features.py'):
        assert sha(ROOT/asset)==sha(SOURCE/asset),asset
    for budget, arm in masks().items():
        mask=np.asarray(arm['mask'],dtype=bool)
        assert mask.shape==(10,30) and np.count_nonzero(~mask)==budget
    inventory=native_inventory()
    assert inventory['tasks']==50
    return inventory


def test_frozen_routing():
    records=read(OFFLINE/'COHORT.json')
    for arm in ('action_budget','rgb_action_budget'):
        budgets=set()
        for record in (records[0],records[-1]):
            ctrl=LearnedController(arm)
            for i,plan in enumerate(read(record['file'])['plans']):
                with np.load(plan['inputs_path'],allow_pickle=False) as obs:
                    decision=ctrl.decide(i,obs['proprio'],obs['input_image'] if ctrl.with_rgb else None)
                    assert decision['privileged_state_used'] is False
                    ctrl.remember(obs['action'])
                assert i or decision['budget']==97
                assert decision['upgrade_count']<=3
                budgets.add(decision['budget'])
        assert budgets=={70,97,150},(arm,budgets)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seal',action='store_true')
    args=parser.parse_args()
    print('NATIVE_INVENTORY',validate_inputs(),flush=True)
    test_frozen_routing()
    print('FROZEN_ROUTING_VERIFIED',flush=True)
    if not args.seal:
        return
    root_eval=ROOT/'robotwin_root'
    paths={*ROOT.glob('*.py'),*ROOT.glob('*.sh'),*root_eval.glob('script/*.py'),
           *ROOT.glob('jobs/*/plan.json'),ROOT/'jobs/RESOURCE_TEMPLATE.json',
           ROOT/'PROTOCOL.json',ROOT/'CASES.json',ROOT/'SELECTORS.json',ROOT/'SCHEDULES.json',
           BASE/'BASE_EXECUTION_MANIFEST.json',BASE/'source_manifest.json',SOURCE/'MANIFEST.json',
           LEGACY_ROSTER,PILOT_ROSTER,NATIVE_LIMITS,(root_eval/'policy/fastwam_policy/deploy_policy.py').resolve()}
    for folder,pattern in (('envs','*.py'),('description/task_instruction','*.json'),('description/utils','*.py'),
                           ('task_config','*.yml')):
        paths.update((ROBOTWIN/folder).rglob(pattern))
    for required in ('analyze.py','sr_adapter.py','cohort.py','worker.sh','runner.py','submit.py'):
        assert ROOT/required in paths
    assert len(list(ROOT.glob('jobs/*/plan.json')))==4
    for p in paths:
        if p.suffix=='.py':
            ast.parse(p.read_text(),filename=str(p))
    document=dict(files={str(p):sha(p) for p in sorted(paths)},scope='all 50 tasks; 300 closed-loop episodes')
    manifest=ROOT/'MANIFEST.json'
    if manifest.exists():
        assert document==read(manifest)
    else:
        write(manifest,document)
    print('SEALED',len(paths),sha(manifest))


if __name__=='__main__':
    main()
