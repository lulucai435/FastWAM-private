"""Report actual online quality/latency and task-clustered paired comparisons."""
import numpy as np
from common import ROOT,BUDGETS,TOLERANCES,read,dump,sha,checked,seal


def errors(actions,reference):
    d=actions.astype(np.float64)-reference.astype(np.float64)
    return np.sqrt((d[:,:8]**2).mean((1,2))),np.sqrt((d**2).mean((1,2))),np.abs(d).max((1,2))


def summary(e,e32,mx,wall,records,tolerance,calls):
    tasks=np.array([s['task_index'] for s in records]);episodes=np.array([s['episode_index'] for s in records])
    return dict(states=len(e),mean_rmse8=float(e.mean()),p90_rmse8=float(np.quantile(e,.9)),
        p99_rmse8=float(np.quantile(e,.99)),max_rmse8=float(e.max()),mean_rmse32=float(e32.mean()),max_abs=float(mx.max()),
        exceedances=int((e>tolerance).sum()),exceedance_fraction=float((e>tolerance).mean()),
        wall_ms=float(wall.mean()),mean_layer_calls=float(np.mean(calls)),
        macro_task_rmse8=float(np.mean([e[tasks==t].mean() for t in np.unique(tasks)])),
        by_task=[dict(task=int(t),n=int((tasks==t).sum()),mean_rmse8=float(e[tasks==t].mean()),
            exceedances=int((e[tasks==t]>tolerance).sum()),wall_ms=float(wall[tasks==t].mean())) for t in np.unique(tasks)],
        by_episode=[dict(episode=int(ep),task=int(tasks[episodes==ep][0]),n=int((episodes==ep).sum()),
            mean_rmse8=float(e[episodes==ep].mean()),exceedances=int((e[episodes==ep]>tolerance).sum())) for ep in np.unique(episodes)])


def cluster_ci(delta,records):
    rng=np.random.default_rng(20261025)
    tasks=np.array([s['task_index'] for s in records]);episodes=np.array([s['episode_index'] for s in records])
    groups={t:np.unique(episodes[tasks==t]) for t in np.unique(tasks)}
    values=[]
    for _ in range(1500):
        indices=[]
        for task in rng.choice(list(groups),len(groups),replace=True):
            for ep in rng.choice(groups[task],len(groups[task]),replace=True):
                indices.extend(np.flatnonzero(episodes==ep))
        values.append(np.mean(delta[indices]))
    return dict(mean=float(delta.mean()),hierarchical_task_episode_ci95=np.quantile(values,[.025,.975]).tolist())


def main():
    job=ROOT/'jobs/test';out=ROOT/'results';out.mkdir(exist_ok=True)
    assert checked(job/'online') and checked(ROOT/'selector')
    records=read(job/'inputs/INPUTS.json');n=len(records)
    actions=[];walls=[];inventories=[]
    for b in BUDGETS:
        path=job/f'budget_{b}';assert checked(path)
        with np.load(path/'sweep.npz') as x:actions.append(x['actions']);walls.append(np.median(x['wall_ms'],axis=1))
        inventories.append(read(path/'RUNTIME.json')['gpu_inventory'])
    actions=np.stack(actions,axis=1);walls=np.stack(walls,axis=1);reference=actions[:,0]
    with np.load(job/'online/online.npz') as x:online={k:x[k] for k in x.files}
    inventories.append(read(job/'online/RUNTIME.json')['gpu_inventory'])
    assert len(set(inventories))==1,'Timings span different GPUs; remeasure before a paired speed claim'
    assert np.isfinite(actions).all() and np.isfinite(online['actions']).all()
    plans=read(ROOT/'SCHEDULES.json')['budgets'];calls=np.array([300-plans[str(b)]['skipped'] for b in BUDGETS])
    E=[];E32=[];MX=[]
    result=dict(job=read(job/'submission.json')['name'] if (job/'submission.json').exists() else None,
        states=n,tasks=12,test_episodes=len({s['episode_index'] for s in records}),
        reference='Same-input same-noise segmented Full; monolithic Full separately quantifies backend numerical difference',
        online_latency_measured=True,sr_measured=False,static={},monolithic={},dynamic={},
        selector=read(ROOT/'selector/SELECTOR.json')['model']['kind'])
    for j,b in enumerate(BUDGETS):
        e,e32,mx=errors(actions[:,j],reference);E.append(e);E32.append(e32);MX.append(mx)
        result['static'][str(b)]=summary(e,e32,mx,walls[:,j],records,.005,np.full(n,calls[j]))
    E=np.stack(E,axis=1);row=np.arange(n)
    for b in (0,25,50):
        p=job/f'baseline_{b}';assert checked(p)
        assert read(p/'RUNTIME.json')['gpu_inventory']==inventories[0]
        with np.load(p/'sweep.npz') as x:
            e,e32,mx=errors(x['actions'],reference);wall=np.median(x['wall_ms'],axis=1)
        result['monolithic'][str(b)]=summary(e,e32,mx,wall,records,.005,np.full(n,calls[BUDGETS.index(b)]))
    val_errors=np.load(ROOT/'selector/development_errors.npz')
    for j,tol in enumerate(TOLERANCES):
        chosen=online['choices'][:,j];rand=online['random_choices'][:,j]
        ci=np.array([BUDGETS.index(int(b)) for b in chosen]);ri=np.array([BUDGETS.index(int(b)) for b in rand])
        assert np.array_equal(np.bincount(ci,minlength=len(BUDGETS)),np.bincount(ri,minlength=len(BUDGETS)))
        assert np.array_equal(online['actions'][:,j],actions[row,ci]),'Selected suffix must reproduce fixed-budget action'
        e,e32,mx=errors(online['actions'][:,j],reference)
        er,er32,mxr=errors(actions[row,ri],reference)
        actual_wall=np.median(online['wall_ms'][:,j],axis=1)
        random_wall=np.median(online['random_wall_ms'][:,j],axis=1)
        current=summary(e,e32,mx,actual_wall,records,tol,calls[ci])
        current['budget_histogram']={str(b):int(np.sum(chosen==b)) for b in BUDGETS}
        current['mean_decision_and_bank_overhead_ms']=float((actual_wall-walls[row,ci]).mean())
        static_ok=np.quantile(val_errors['rmse8'][val_errors['validation_ids']],.9,axis=0)<=tol
        sj=int(np.argmin(np.where(static_ok,calls,np.inf)))
        oracle=np.argmin(np.where(E<=tol,calls[None],np.inf),axis=1)
        result['dynamic'][str(tol)]=dict(selected=current,
            random=summary(er,er32,mxr,random_wall,records,tol,calls[ri]),
            error_delta_vs_same_budget_random=cluster_ci(e-er,records),
            error_delta_vs_fixed50=cluster_ci(e-E[:,BUDGETS.index(50)],records),
            latency_delta_vs_same_budget_random=cluster_ci(actual_wall-random_wall,records),
            validation_selected_static_budget=BUDGETS[sj],
            oracle_budget_histogram={str(b):int(np.sum(oracle==k)) for k,b in enumerate(BUDGETS)},
            oracle_mean_layer_calls=float(calls[oracle].mean()),
            note='Oracle is post-hoc diagnostic only; no oracle actions or future states enter selector')
    dump(out/'RESULTS.json',result)
    lines=['# 全局相似度＋ACS表库＋在线动态预算','',
        f"12个任务共享一张相似度表；{n}个测试状态、{result['test_episodes']}个独立测试episode。选择器类型：{result['selector']}。",'',
        '实际在线耗时包括浅层指标、CPU传输、预算预测、调度表选择、前缀/后缀图边界和video/action推理。排除解码/H2D、编译和预热。没有测量闭环SR。','',
        '动作偏差参照同一分段运行时的Full，普通不分段Full的数值差异独立报告。所有任务均参与校准，因此这里是跨episode验证，不是未校准任务验证。','',
        '|方法|平均RMSE8|P99 RMSE8|超0.005状态|完整推理ms|','|---|---:|---:|---:|---:|']
    for b in (0,25,50):
        s=result['monolithic'][str(b)]
        lines.append(f"|普通固定{b}%|{s['mean_rmse8']:.6f}|{s['p99_rmse8']:.6f}|{s['exceedances']}|{s['wall_ms']:.3f}|")
    for b,s in result['static'].items():
        lines.append(f"|分段固定{b}%|{s['mean_rmse8']:.6f}|{s['p99_rmse8']:.6f}|{s['exceedances']}|{s['wall_ms']:.3f}|")
    d=result['dynamic']['0.005']
    for name,s in [('动态预算',d['selected']),('同预算随机分配',d['random'])]:
        lines.append(f"|{name}|{s['mean_rmse8']:.6f}|{s['p99_rmse8']:.6f}|{s['exceedances']}|{s['wall_ms']:.3f}|")
    lines+=['',f"动态预算分布：{d['selected']['budget_histogram']}",'',
        f"相对同预算随机分配的RMSE差及任务/episode分层bootstrap区间：{d['error_delta_vs_same_budget_random']}",'',
        '完整JSON同时保留3个误差容忍度、所有任务/episode、尾部误差和时延。不能仅以平均RMSE推断任务成功率。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    seal(out,['RESULTS.json','REPORT.md'],online_latency_measured=True,sr_measured=False)
    print('EXPERIMENT_COMPLETE',out/'REPORT.md',flush=True)


if __name__=='__main__':main()
