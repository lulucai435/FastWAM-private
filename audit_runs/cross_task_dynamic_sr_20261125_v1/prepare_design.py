"""Freeze a census of tasks and two outcome-independent native scenes per task."""
import json
from pathlib import Path
import random

import yaml

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent/'next_wam_20261022_v1/fastwam_source/third_party/RoboTwin'


def read(path):
    return json.loads(path.read_text())


def save_immutable(path, value):
    if path.exists():
        assert read(path)==value,path
    else:
        path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')


def main():
    limits = yaml.safe_load((SOURCE/'task_config/_eval_step_limit.yml').read_text())
    tasks = sorted(limits)
    assert set(tasks)=={p.stem for p in (SOURCE/'envs').glob('*.py') if not p.name.startswith('_')}
    assert set(tasks)=={p.stem for p in (SOURCE/'description/task_instruction').glob('*.json')}
    legacy = sorted(r['official_task_name'] for r in read(ROOT.parent/'corrected_budget_sr_20261109_v1/TASKS.json'))
    extra = sorted(set(tasks)-set(legacy))
    pilot = read(ROOT.parent/'cross_task_budget_pilot_20261119_v1/PROTOCOL.json')['tasks']
    assert (len(tasks),len(legacy),len(extra))==(50,12,38)
    arms = ['fixed97','action_budget','rgb_action_budget']
    shards = {f's{i}':[] for i in range(4)}
    loads = dict.fromkeys(shards,0)
    for group in (legacy,extra):
        counts = dict.fromkeys(shards,0)
        for t in sorted(group,key=lambda t:(-limits[t],t)):
            shard=min(shards,key=lambda k:(counts[k],loads[k],k))
            shards[shard].append(t)
            counts[shard]+=1
            loads[shard]+=limits[t]
    for index,(shard,members) in enumerate(shards.items()):
        rng = random.Random(20261125+index)
        old = [t for t in members if t in legacy]
        new = [t for t in members if t in extra]
        rng.shuffle(old)
        rng.shuffle(new)
        order=[]
        while new or old:
            order.extend(new[:3])
            del new[:3]
            if old:
                order.append(old.pop())
        shards[shard]=order
    seeds = {t:1960700000+1000*i for i,t in enumerate(tasks)}
    design = dict(tasks=tasks,legacy_tasks=legacy,expansion_tasks=extra,prior_four_task_static_pilot=pilot,
                  shards=shards,arms=arms,scenes_per_task=2,maximum_rollouts=300,method='search',
                  seed=42,H=32,N=10,replan_steps=8,sigma_shift=5.,seed_stride=100,max_seed_candidates=100,
                  task_seed_starts=seeds,task_method_timeout_seconds=10800,phase_timeout_seconds=35900,
                  first_plan_budget=97,low_budget=70,high_budget=150,max_high_plans=3,
                  task_universe='All 50 tasks in the pinned RoboTwin native evaluator and instruction catalog',
                  domain='demo_clean, unseen instruction, native randomized initial poses without forced perturbation',
                  cohort_rule='First native expert-admissible seed in each disjoint preset interval. No policy-outcome selection.',
                  primary='Task-macro paired success-rate difference of each deployable selector vs fixed97 in the external 38; compare against original 12 under this same design',
                  secondary='Action-block calls and inference/selector latency per plan and per rollout. RGB vs action-only on identical scenes.',
                  frozen_selector_source='phase_budget_closed_loop_20261125_v1/SELECTORS.json')
    by_task={}
    for task in tasks:
        rows=[]
        for scene in range(2):
            start=seeds[task]+100*scene
            for index,arm in enumerate(arms):
                rows.append(dict(task=task,scene_id=scene,case_id=3*scene+index,arm=arm,name=arm,
                                 pair_index=scene,control_index=3*scene,seed_interval_start=start,
                                 seed_interval_end_exclusive=start+100))
        by_task[task]=rows
    save_immutable(ROOT/'PROTOCOL.json', design)
    save_immutable(ROOT/'CASES.json',dict(tasks=by_task))
    for name,members in shards.items():
        print(name,len(members),'tasks',6*len(members),'rollouts',members[0])


if __name__=='__main__':
    main()
