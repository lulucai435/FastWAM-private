"""Use the original 36 calibration states; never fit on evaluation observations."""
import importlib.util
import sys
import numpy as np
from trial import *

def main():
    assert not (ROOT/'MANIFEST.json').exists(),'Already sealed'
    sys.path.insert(0,str(GLOBAL))
    spec=importlib.util.spec_from_file_location('pooled_prepare',GLOBAL/'prepare.py')
    pooled=importlib.util.module_from_spec(spec);spec.loader.exec_module(pooled)
    states=[s for s in read(BASE/'INPUTS.json')['states'] if s['episode_rank']==0]
    assert len(states)==36
    matrices=[];receipts={}
    for s in states:
        folder=pooled.CAL/'features/calibration'/f"state_{s['id']:03d}"
        r=read(folder/'COMPLETE.json');path=folder/'similarities.npz'
        assert sha(path)==r['files']['similarities.npz']
        receipts[str(path)]=sha(path);receipts[str(folder/'COMPLETE.json')]=sha(folder/'COMPLETE.json')
        with np.load(path) as a:matrices.append(a['cosine'])
    matrices=np.stack(matrices);assert matrices.shape==(36,30,10,10)
    mean=matrices.mean(axis=0,dtype=np.float64)
    np.testing.assert_array_equal(mean,np.load(GLOBAL/'similarity.npy'))
    global_plans=read(GLOBAL/'SCHEDULES.json')['budgets']
    for b in BUDGETS:
        np.testing.assert_array_equal(pooled.solve(mean,b)[0],global_plans[str(b)]['mask'])
    tasks={};task_sims=[]
    for task in range(12):
        indices=[i for i,s in enumerate(states) if s['task_index']==task]
        assert len(indices)==3
        ss=[states[i] for i in indices]
        assert {s['rollout_phase'] for s in ss}=={'early','middle','late'}
        assert len({s['episode_index'] for s in ss})==1
        sim=matrices[indices].mean(axis=0,dtype=np.float64);task_sims.append(sim)
        plans={}
        for b in BUDGETS:
            mask,repairs=pooled.solve(sim,b);g=np.asarray(global_plans[str(b)]['mask'],dtype=bool)
            np.testing.assert_array_equal((~mask).sum(0),(~g).sum(0))
            assert not mask[0].any() and not mask[1,:3].any() and not mask.all(1).any()
            plans[str(b)]=dict(mask=mask.tolist(),calls=int((~mask).sum()),changed_cells=int((mask!=g).sum()),repairs=repairs)
        tasks[str(task)]=dict(calibration_state_ids=[s['id'] for s in ss],calibration_episode=ss[0]['episode_index'],budgets=plans)
    np.save(ROOT/'task_similarities.npy',np.stack(task_sims))
    test=read(INDICATORS/'jobs/world/test/inputs/INPUTS.json')
    assert len(test)==142 and {s['task_index'] for s in test}==set(range(12))
    assert not {s['episode_index'] for s in states}&{s['episode_index'] for s in test}
    dump(ROOT/'INPUTS.json',test)
    dump(ROOT/'SCHEDULES.json',dict(budgets=list(BUDGETS),global_plans={str(b):global_plans[str(b)] for b in BUDGETS},tasks=tasks,calibration_receipts=receipts))
    dump(ROOT/'PROTOCOL.json',dict(objective='Determine whether per-task ACS tables reduce the high-budget error increase observed with a pooled table',
        methods=['global36','task3'],budgets=list(BUDGETS),actual_calls={str(b):300-global_plans[str(b)]['skipped'] for b in BUDGETS},
        calibration='Original 36 states: 12 tasks x one calibration episode x early/middle/late; global mean36 vs own-task mean3; identical solver and per-layer quotas',
        evaluation='142 states,12 tasks,one different recorded episode per task; same observations/noise; eager BF16 action H32,N10,sigma_shift5',
        metric='RMSE of normalized first8 action time steps x14 dimensions relative to same-input eager Full; equal-state mean primary, task-macro and tails secondary',
        gates=['Reconstruct original global similarity and masks exactly','Equal per-layer recompute quotas and protected prefix for all methods','Native Full parity per episode','Exact Full and global-budget action parity with archived indicator results on every state','Repeated inference and A/B/A cache reset parity per episode'],
        analysis='Paired task3-minus-global36 errors; report all12 tasks and clustered bootstrap over tasks (one test episode/task); no state-independent significance claims',
        limitations=['Reused exploratory test episodes, not blind validation','Only3 calibration states/task; table specialization and calibration sample count are confounded','All tasks seen in calibration; task identity supplied, no unseen-task claim','No rollout SR or deployment latency measurement; thresholds are not safety guarantees']))
    plan=read(INDICATORS/'jobs/world/plan.json')
    plan.update(name='fastwam-task-specific-acs-20261028-v1',command=f'timeout --signal=TERM --kill-after=60s 14400 bash {ROOT}/worker.sh',max_running_seconds=14400,
        authorization='用户同意尝试每任务专属相似度表，与全局共享表在相同预算下对照',scope='One GPU offline paired global36/task3 ACS evaluation;142states x budgets50/60/75')
    dump(ROOT/'jobs/main/plan.json',plan)
    print('PREPARED',len(test),'states; changed schedule cells by task:',{t:{b:p['changed_cells'] for b,p in x['budgets'].items()} for t,x in tasks.items()},flush=True)

if __name__=='__main__':main()
