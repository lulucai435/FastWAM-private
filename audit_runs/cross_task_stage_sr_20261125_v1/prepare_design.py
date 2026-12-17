"""Pair the original simulator phase rule with fixed97 on native compatible tasks."""
import json
from pathlib import Path

import yaml

from stage_tasks import SUPPORTED_TASKS

ROOT = Path(__file__).resolve().parent
MAIN = ROOT.parent/'cross_task_dynamic_sr_20261125_v1'
ROBOTWIN = ROOT.parent/'next_wam_20261022_v1/fastwam_source/third_party/RoboTwin'


def save(path,obj):
    if path.exists():
        assert json.loads(path.read_text())==obj
    else:
        path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')


def main():
    design=json.loads((MAIN/'PROTOCOL.json').read_text())
    tasks=sorted(SUPPORTED_TASKS)
    assert len(tasks)==len(set(tasks)) and set(tasks)<=set(design['tasks'])
    assert {'hanging_mug','handover_block'}<=set(tasks)
    arms=['fixed97','stage_budget']
    legacy=sorted(set(tasks)&set(design['legacy_tasks']))
    expansion=sorted(set(tasks)&set(design['expansion_tasks']))
    assert len(expansion)>=8
    limits=yaml.safe_load((ROBOTWIN/'task_config/_eval_step_limit.yml').read_text())
    shards={'s0':[], 's1':[]}
    loads=dict.fromkeys(shards,0)
    for group in (expansion,legacy):
        for t in sorted(group,key=lambda t:(-limits[t],t)):
            shard=min(shards,key=lambda k:(loads[k],len(shards[k]),k))
            shards[shard].append(t)
            loads[shard]+=limits[t]
    fields=('method','seed','H','N','replan_steps','sigma_shift','seed_stride','max_seed_candidates',
            'first_plan_budget','max_high_plans','low_budget','high_budget','cohort_rule','domain')
    protocol={k:design[k] for k in fields}
    seeds={t:design['task_seed_starts'][t] for t in tasks}
    protocol.update(tasks=tasks,legacy_tasks=legacy,expansion_tasks=expansion,arms=arms,shards=shards,
                    task_seed_starts=seeds,scenes_per_task=2,maximum_rollouts=len(tasks)*4,
                    task_method_timeout_seconds=10800,phase_timeout_seconds=21500,
                    purpose='Same-seed native fixed97 vs stage-dependent 70/97/150; current simulator contacts and a task-audited target')
    parent_cases=json.loads((MAIN/'CASES.json').read_text())['tasks']
    cases={}
    for task in tasks:
        rows=[]
        for scene in range(2):
            parent=parent_cases[task][scene*3]
            for i,arm in enumerate(arms):
                rows.append(dict(parent,name=arm,arm=arm,control_index=2*scene,case_id=2*scene+i))
        cases[task]=rows
    save(ROOT/'PROTOCOL.json',protocol)
    save(ROOT/'CASES.json',dict(tasks=cases))
    print('PHYSICAL_STUDY',len(legacy),len(expansion),protocol['maximum_rollouts'])


if __name__=='__main__':
    main()
