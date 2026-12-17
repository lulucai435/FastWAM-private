"""Paired privileged diagnostic; keep calibration/online/speed claims separate."""
import csv
import numpy as np
from trial import *

def main():
    rows=read(ROOT/'INPUTS.json');tasks=np.array([s['task_index'] for s in rows]);n=len(rows)
    errors=np.empty((n,2,3));changes=np.empty((n,3),dtype=int);scores=np.empty((n,3,2))
    for i,s in enumerate(rows):
        p=ROOT/'collected'/f"{s['id']:05d}";receipt=checked(p);assert receipt and receipt['input_sha256']==s['observation_sha256']
        plans=read(p/'SCHEDULES.json')
        with np.load(p/'arrays.npz') as a:
            for j,b in enumerate(BUDGETS):
                for m,name in enumerate(('global','input')):errors[i,m,j]=rmse8(a[f'{name}_{b}'],a['reference'])
                entry=plans[str(b)];changes[i,j]=entry['changed_cells'];scores[i,j]=[entry['global_score_on_input_profile'],entry['input_schedule_score']]
    out=ROOT/'results';out.mkdir(exist_ok=True);rng=np.random.default_rng(20261028);result={}
    for j,b in enumerate(BUDGETS):
        g,a=errors[:,:,j].T;delta=a-g
        per_task=[dict(task=k,n=int((tasks==k).sum()),global_rmse8=float(g[tasks==k].mean()),input_rmse8=float(a[tasks==k].mean()),delta=float(delta[tasks==k].mean()),mean_changed_cells=float(changes[tasks==k,j].mean())) for k in range(12)]
        macro=np.array([x['delta'] for x in per_task]);draws=macro[rng.integers(0,12,(10000,12))].mean(1)
        result[str(b)]=dict(calls={50:165,60:138,75:97}[b],global_mean_rmse8=float(g.mean()),input_mean_rmse8=float(a.mean()),relative_reduction=float(1-a.mean()/g.mean()),
            global_p99=float(np.quantile(g,.99)),input_p99=float(np.quantile(a,.99)),
            improved=int((delta<0).sum()),equal=int((delta==0).sum()),worsened=int((delta>0).sum()),
            tasks_improved=int((macro<0).sum()),task_macro_delta=float(macro.mean()),task_bootstrap_ci95=np.quantile(draws,[.025,.975]).tolist(),
            mean_changed_cells=float(changes[:,j].mean()),identical_schedules=int((changes[:,j]==0).sum()),
            mean_cosine_objective_gain=float(np.mean(scores[:,j,1]-scores[:,j,0])),per_task=per_task)
    dump(out/'RESULTS.json',dict(complete=True,privileged_offline=True,not_rmse_optimal_oracle=True,states=n,tasks=12,budgets=result,protocol=read(ROOT/'PROTOCOL.json')))
    save_npz(out/'errors.npz',errors=errors,changed_cells=changes,cosine_scores=scores,task_ids=tasks,budgets=np.array(BUDGETS))
    with (out/'per_state.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['state','task','episode','frame','budget','global_rmse8','input_rmse8','changed_cells','global_cosine_score','input_cosine_score'])
        for i,s in enumerate(rows):
            for j,b in enumerate(BUDGETS):w.writerow([s['id'],s['task_index'],s['episode_index'],s['frame_index'],b,*errors[i,:,j],changes[i,j],*scores[i,j]])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(3,4,figsize=(14,10),sharex=True,sharey=True,constrained_layout=True)
    for k,ax in enumerate(axs.flat):
        idx=np.flatnonzero(tasks==k)
        for i in idx:
            ax.plot(BUDGETS,errors[i,0],color='#31688e',alpha=.15,lw=.7)
            ax.plot(BUDGETS,errors[i,1],color='#c65f25',alpha=.15,lw=.7)
        ax.plot(BUDGETS,errors[idx,0].mean(0),'o-',color='#31688e',label='Shared profile')
        ax.plot(BUDGETS,errors[idx,1].mean(0),'s--',color='#c65f25',label='Input Full profile')
        ax.set_title(f'Task {k} | n={len(idx)}');ax.set_xticks(BUDGETS);ax.grid(alpha=.2)
    axs.flat[0].legend();fig.supxlabel('Nominal cache budget (%)');fig.supylabel('Normalized action RMSE (first 8 actions)')
    fig.suptitle('Privileged offline input-specific ACS | equal per-layer recompute counts')
    fig.savefig(out/'by_task.png',dpi=170);fig.savefig(out/'by_task.pdf');plt.close(fig)
    seal(out,['RESULTS.json','errors.npz','per_state.csv','by_task.png','by_task.pdf'])
    print('COMPLETE',json.dumps({b:{k:v for k,v in x.items() if k!='per_task'} for b,x in result.items()}),flush=True)

if __name__=='__main__':main()
