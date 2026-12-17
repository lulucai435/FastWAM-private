"""Paired error summaries with task-clustered uncertainty; no SR inference."""
import csv
import numpy as np
from trial import *

def main():
    rows=read(ROOT/'INPUTS.json');bank=read(ROOT/'SCHEDULES.json');task_ids=np.array([r['task_index'] for r in rows])
    errors=np.empty((len(rows),2,len(BUDGETS)))
    for i,s in enumerate(rows):
        p=ROOT/'collected'/f"{s['id']:05d}";r=checked(p);assert r and r['input_sha256']==s['observation_sha256']
        with np.load(p/'arrays.npz') as a:
            for m,name in enumerate(('global','task')):
                for j,b in enumerate(BUDGETS):errors[i,m,j]=rmse8(a[f'{name}_{b}'],a['reference'])
    out=ROOT/'results';out.mkdir(exist_ok=True)
    with (out/'per_state.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['state_id','task_index','episode_index','frame_index','budget','global_rmse8','task_rmse8','delta_task_minus_global'])
        for i,s in enumerate(rows):
            for j,b in enumerate(BUDGETS):w.writerow([s['id'],s['task_index'],s['episode_index'],s['frame_index'],b,*errors[i,:,j],errors[i,1,j]-errors[i,0,j]])
    summary={};rng=np.random.default_rng(20261028)
    for j,b in enumerate(BUDGETS):
        g,t=errors[:,:,j].T;delta=t-g
        per_task=[dict(task_index=k,n=int((task_ids==k).sum()),global_mean_rmse8=float(g[task_ids==k].mean()),task_mean_rmse8=float(t[task_ids==k].mean()),delta=float(delta[task_ids==k].mean()),changed_mask_cells=bank['tasks'][str(k)]['budgets'][str(b)]['changed_cells']) for k in range(12)]
        macro=np.array([r['delta'] for r in per_task]);draws=macro[rng.integers(0,12,(10000,12))].mean(1)
        summary[str(b)]=dict(actual_calls=300-bank['global_plans'][str(b)]['skipped'],
            global_mean_rmse8=float(g.mean()),task_mean_rmse8=float(t.mean()),paired_mean_delta=float(delta.mean()),
            relative_mean_reduction=float(1-t.mean()/g.mean()),global_p99=float(np.quantile(g,.99)),task_p99=float(np.quantile(t,.99)),
            states_improved=int((delta<0).sum()),states_equal=int((delta==0).sum()),states_worsened=int((delta>0).sum()),
            tasks_improved=int((macro<0).sum()),task_macro_delta=float(macro.mean()),task_bootstrap_ci95=np.quantile(draws,[.025,.975]).tolist(),per_task=per_task)
    dump(out/'RESULTS.json',dict(complete=True,states=len(rows),tasks=12,paired_inputs_verified=True,methods=['global36','task3'],budgets=summary,protocol=read(ROOT/'PROTOCOL.json')))
    save_npz(out/'errors.npz',errors=errors,task_ids=task_ids,budgets=np.array(BUDGETS))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(3,4,figsize=(14,10),sharex=True,sharey=True,constrained_layout=True)
    for k,ax in enumerate(axs.flat):
        idx=np.flatnonzero(task_ids==k)
        for i in idx:
            ax.plot(BUDGETS,errors[i,0],color='#31688e',alpha=.16,lw=.7)
            ax.plot(BUDGETS,errors[i,1],color='#c65f25',alpha=.16,lw=.7)
        ax.plot(BUDGETS,errors[idx,0].mean(0),'o-',color='#31688e',label='Global36')
        ax.plot(BUDGETS,errors[idx,1].mean(0),'s--',color='#c65f25',label='Task3')
        ax.set_title(f'Task {k} | {len(idx)} states');ax.set_xticks(BUDGETS);ax.grid(alpha=.2)
    axs.flat[0].legend();fig.supxlabel('Nominal cache budget (%)');fig.supylabel('Normalized action RMSE (first 8 actions)')
    fig.suptitle('Shared versus per-task ACS: equal per-layer recompute counts')
    fig.savefig(out/'by_task.png',dpi=170);fig.savefig(out/'by_task.pdf');plt.close(fig)
    seal(out,['RESULTS.json','errors.npz','per_state.csv','by_task.png','by_task.pdf'])
    print('COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__':main()
