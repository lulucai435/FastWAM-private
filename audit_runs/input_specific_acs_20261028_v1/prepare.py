"""Freeze the comparison before collecting privileged input-specific profiles."""
import shutil
import numpy as np
from trial import *
from scheduling import solve

def main():
    assert not (ROOT/'MANIFEST.json').exists()
    old=AUDIT/'task_specific_acs_20261028_v1'
    shutil.copyfile(old/'INPUTS.json',ROOT/'INPUTS.json')
    plans=read(GLOBAL/'SCHEDULES.json')['budgets']
    for b in BUDGETS:
        np.testing.assert_array_equal(solve(np.load(GLOBAL/'similarity.npy'),b)[0],plans[str(b)]['mask'])
    dump(ROOT/'SCHEDULES.json',dict(global_plans={str(b):plans[str(b)] for b in BUDGETS}))
    dump(ROOT/'PROTOCOL.json',dict(objective='Compare shared calibration ACS with a same-input Full-trajectory cosine profile at exactly equal per-layer recompute budgets',
        methods=['global36','input_full_profile'],budgets=list(BUDGETS),actual_calls={str(b):300-plans[str(b)]['skipped'] for b in BUDGETS},
        inputs='Same142 recorded states across12tasks/12episodes as prior indicator and task-specific diagnostics; fixed observation and initial noise',
        profile='Full trace residual[step,layer,batch,token,hidden]; original similarity_metrics produces cosine[layer,anchor,target]; no averaging across other states',
        solver='Exact frozen global ACS solver; unchanged per-layer quotas, mandatory step0 and step1 first3layers, no all-cached denoise step',
        metric='RMSE on normalized first8 action time steps x14dimensions relative to same-input eager Full',
        privileged=True,online_method=False,sr_measured=False,deployment_latency_measured=False,
        gates=['Full exact vs native and archived Full','Traced Full exactly equals untraced Full for every input','Shared actions exact vs archived outputs for all budgets','Input-specific masks preserve every layer recompute count','Repeat inference and A/B/A cache-reset parity per episode'],
        analysis='Paired input-specific-minus-global RMSE; per-task means and task-cluster bootstrap; report schedule cell changes and own-profile cosine objective scores',
        limitations=['Profile consumes future Full residuals from the evaluated input; deliberately privileged offline diagnostic, not deployable acceleration',
            'Not an action-RMSE-optimal oracle or a rigorous upper bound; cosine objective and constrained solver can miss better schedules',
            'Reused exploratory episodes, not fresh blind test; one episode/task and correlated states',
            'Full pass, tracing and CPU ACS costs are not hidden in a speed claim: no speed claim is made',
            'Negative results do not rule out other objectives or dynamic refresh methods']))
    p=read(old/'jobs/main/plan.json')
    p.update(name='fastwam-input-specific-acs-20261028-v1',command=f'timeout --signal=TERM --kill-after=60s 14400 bash {ROOT}/worker.sh',
        authorization='用户同意先完整运行当前输入，生成输入专属相似度表，在相同预算下与共享表做离线对照',scope='Privileged offline input-specific ACS diagnostic;142states x budgets50/60/75; no SR/speed claim')
    dump(ROOT/'jobs/main/plan.json',p)
    print('PREPARED142states x3budgets; unchanged global masks reproduced exactly',flush=True)

if __name__=='__main__':main()
