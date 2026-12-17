"""Check fixed assets, causal routing, cohort separation and immutable sources."""
from collections import Counter
from pathlib import Path
import numpy as np
from common import ROOT, PARENT, BASE, SMOKE, canonical_pair, cases, execution_order, masks, protocol, read, sha, write
from learned_controller import LearnedController
from phase_controller import PhaseController


def verify_masks():
    for budget, spec in masks().items():
        mask = np.asarray(spec['mask'],dtype=bool)
        assert mask.shape==(10,30) and (~mask).sum()==budget
        assert not mask[0].any() and not mask[-1].any() and not mask[1,:3].any()
        assert not mask.all(axis=1).any()


def verify_cohorts():
    design = protocol()
    assert design['maximum_rollouts']==88
    files = []
    seeds = set()
    for task in design['tasks']:
        rows = cases(task)
        order = execution_order(design['scenes_per_task'])
        assert len(rows)==44 and sorted(order)==list(range(len(rows)))
        handled = set()
        for case_id in order:
            case = rows[case_id]
            scene = case['scene_id']
            pair = canonical_pair(task,case_id)
            assert pair is not None and scene!=0
            if scene not in handled:
                assert case['arm']=='fixed97'
                handled.add(scene)
                files.append(PARENT/'pairs'/task/f'{scene:04d}.json')
            seeds.add((task,pair['scene_seed']))
        assert handled==set(range(1,12))
    selectors = read(ROOT/'SELECTORS.json')
    assert {tuple(x) for x in selectors['test_scene_seeds']}==seeds
    assert not seeds.intersection(tuple(x) for x in selectors['train_scene_seeds'])
    return files


def replay_selectors():
    train = ROOT.parent/'rgb_action_phase_20261125_v1'
    records = read(train/'COHORT.json')
    for arm in ('action_budget','rgb_action_budget','stage_budget'):
        budgets = Counter()
        tasks = set()
        for record in records:
            task = record['task']
            if task in tasks:
                continue
            tasks.add(task)
            learned = arm!='stage_budget'
            controller = LearnedController(arm) if learned else PhaseController(arm)
            rows = read(record['file'])['plans']
            counts = Counter()
            for index, plan in enumerate(rows):
                if learned:
                    with np.load(plan['inputs_path'],allow_pickle=False) as data:
                        decision = controller.decide(index,data['proprio'],data['input_image'] if controller.with_rgb else None)
                        controller.remember(data['action'])
                    assert decision['privileged_state_used'] is False
                else:
                    decision = controller.decide(plan['stage_observation'],index)
                if index==0:
                    assert decision['budget']==97
                counts[decision['budget']] += 1
            assert counts[150]<=3
            budgets.update(counts)
        assert set(budgets)=={70,97,150}
        print('REPLAY',arm,dict(budgets),flush=True)


def main():
    verify_masks()
    pairs = verify_cohorts()
    replay_selectors()
    offline = ROOT.parent/'rgb_action_phase_20261125_v1'
    smoke = ROOT.parent/'sim_subtask_budget_20261125_v1'
    paths = sorted({*ROOT.glob('*.py'),*ROOT.glob('*.sh'),*ROOT.glob('robotwin_root/script/*.py'),
                    *ROOT.glob('jobs/*/plan.json'), *ROOT.glob('jobs/RESOURCE_TEMPLATE.json'), *pairs,
                   ROOT/'PROTOCOL.json',ROOT/'CASES.json',ROOT/'SCHEDULES.json',ROOT/'SELECTORS.json',
                   PARENT/'MANIFEST.json',smoke/'MANIFEST.json',offline/'COHORT.json',offline/'compare.py',
                   BASE/'BASE_EXECUTION_MANIFEST.json',BASE/'source_manifest.json',
                   Path(ROOT/'robotwin_root/policy/fastwam_policy/deploy_policy.py').resolve()})
    write(ROOT/'MANIFEST.json',dict(files={str(path):sha(path) for path in paths}))
    print('PHASE_SR_PREFLIGHT_OK',len(paths),flush=True)


if __name__=='__main__':
    main()
