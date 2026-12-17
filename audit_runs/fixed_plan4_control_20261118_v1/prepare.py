"""Copy exactly the existing six canonical scenes and pin comparison records."""
import shutil
from common import ROOT,PARENT,read,write,sha


def main():
    assert not (ROOT/'MANIFEST.json').exists()
    complete=read(PARENT/'jobs/COMPLETE.json')
    assert complete['rollouts']==18 and complete['result_sha256']==sha(PARENT/'results/RESULTS.json')
    tasks=['handover_block','hanging_mug'];entries={};pins={}
    for task in tasks:
        rows=[]
        for scene in range(3):
            original=PARENT/'pairs'/task/f'{scene:04d}.json'
            new=ROOT/'pairs'/task/f'{scene:04d}.json';new.parent.mkdir(parents=True,exist_ok=True)
            if new.exists():assert new.read_bytes()==original.read_bytes()
            else:shutil.copy2(original,new)
            pair=read(new);refs={}
            for key,offset in [('source_control',0),('source_acquire',1)]:
                p=PARENT/'runs'/task/'search/episodes'/f'{scene*3+offset:04d}.json'
                value=read(p);assert value['pair_sha256']==sha(new)
                refs[key]=dict(path=str(p),sha256=sha(p));pins[str(p)]=sha(p)
            row=dict(task=task,case_id=scene,scene_id=scene,scene_seed=pair['scene_seed'],kind='fixed_plan',
                name='fixed_plan4_once',arm='fixed_plan4_once',control_index=scene*3,
                source_acquire_index=scene*3+1,pair_sha256=sha(new),**refs)
            row['source_acquire_trigger_plan']=read(refs['source_acquire']['path'])['trigger_plan']
            row['same_schedule_as_acquire']=row['source_acquire_trigger_plan']==3
            rows.append(row);pins[str(original)]=sha(original);pins[str(new)]=sha(new)
        entries[task]=rows
    assert sum(c['same_schedule_as_acquire'] for rows in entries.values() for c in rows)==5
    write(ROOT/'CASES.json',dict(tasks=entries,source_files=pins))
    write(ROOT/'PROTOCOL.json',dict(tasks=tasks,arms=['fixed_plan4_once'],method='search',
        case_order={'handover_block':[2,0,1],'hanging_mug':[0,1,2]},
        case_order_reason='Run the one structurally different trigger-position case first; all6 required regardless of results',
        maximum_rollouts=6,scenes_per_task=3,first_plan_budget=97,trigger_plan_index0=3,
        trigger_plan_number1=4,low_budget=97,high_budget=165,max_upgrades=1,
        H=32,N=10,replan_steps=8,sigma_shift=5.,seed=42,
        task_method_timeout_seconds=10800,phase_timeout_seconds=21600,
        selection='All6 original canonical scenes, no admission, no policy-outcome filtering',
        decision='Only plan index; current simulator state is diagnostic',
        same_schedule_expected_cases=5,
        different_schedule_case={'task':'handover_block','scene_id':2,'stage_trigger_index0':2,'fixed_trigger_index0':3},
        timing='New GPU allocation; latency is ancillary. Diagnostic observation time separated from pure position selection.',
        scope='Follow-up fixed-position control on pilot scenes; not a held-out generalization result'))
    print('PREPARED6_EXISTING_SCENES',flush=True)


if __name__=='__main__':main()
