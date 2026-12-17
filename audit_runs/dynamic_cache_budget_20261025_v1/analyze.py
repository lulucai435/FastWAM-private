"""Episode-separated comparisons. Candidate-only timing is never online speedup."""
import argparse
import time
from pathlib import Path
import numpy as np
from common import ROOT,BUDGETS,read,dump,sha
from budget_selectors import fit_routes,predict,choose


def aggregate(err,wall,choices,episodes,tolerance,full_counts):
    i=np.arange(len(choices));e=err[i,choices];w=wall[i,choices]
    ep=np.unique(episodes)
    return dict(n=len(i),episodes=len(ep),mean_rmse8=float(e.mean()),p90_rmse8=float(np.quantile(e,.9)),
        max_rmse8=float(e.max()),exceedance=float(np.mean(e>tolerance)),
        episode_mean_rmse8=float(np.mean([e[episodes==k].mean() for k in ep])),
        candidate_only_wall_ms=float(w.mean()),mean_layer_calls=float(full_counts[choices].mean()),
        budget_histogram={str(b):int(np.sum(choices==j)) for j,b in enumerate(BUDGETS)},
        by_episode=[dict(episode=int(k),n=int(np.sum(episodes==k)),
            mean_rmse8=float(e[episodes==k].mean()),exceedance=float(np.mean(e[episodes==k]>tolerance)),
            candidate_only_wall_ms=float(w[episodes==k].mean())) for k in ep])


def random_control(err,wall,choices,tolerance,episodes):
    rng=np.random.default_rng(20261025)
    row=np.arange(len(choices))
    scores=[]
    for _ in range(500):
        shuffled=rng.permutation(choices)
        e=err[row,shuffled]
        scores.append([e.mean(),np.mean(e>tolerance),wall[row,shuffled].mean()])
    scores=np.asarray(scores)
    selected=err[row,choices]
    hist=np.bincount(choices,minlength=len(BUDGETS))/len(choices)
    expected=err@hist
    groups=np.unique(episodes)
    deltas=[]
    for _ in range(1000):
        sampled=rng.choice(groups,len(groups),replace=True)
        ids=np.concatenate([np.flatnonzero(episodes==g) for g in sampled])
        deltas.append((selected[ids]-expected[ids]).mean())
    return dict(mean_rmse8=float(scores[:,0].mean()),
        mean_rmse8_interval_5_95=np.quantile(scores[:,0],[.05,.95]).tolist(),
        exceedance=float(scores[:,1].mean()),candidate_only_wall_ms=float(scores[:,2].mean()),
        random_fraction_as_good_or_better=float(np.mean(scores[:,0]<=selected.mean())),
        selected_minus_random_rmse8=float((selected-expected).mean()),
        episode_bootstrap_delta_ci95=np.quantile(deltas,[.025,.975]).tolist(),
        note='Identical budget counts; similar but not guaranteed identical wall latency. Bootstrap uses episodes, not iid frames.')


def rank(x):
    u,inv,count=np.unique(x,return_inverse=True,return_counts=True)
    start=np.cumsum(count)-count
    return (start+(count-1)/2)[inv]


def correlation(x,y):
    a,b=rank(x),rank(y)
    if a.std()<1e-12 or b.std()<1e-12:return None
    return float(np.corrcoef(a,b)[0,1])


def main(out):
    receipt=read(out/'COMPLETE.json')
    assert receipt['manifest_sha256']==sha(ROOT/'MANIFEST.json')
    for f,h in receipt['files'].items():assert sha(out/f)==h,f
    records=read(out/'inputs/INPUTS.json');features=read(out/'FEATURES.json')
    with np.load(out/'sweep.npz') as data:
        actions=data['actions'].astype(np.float64)
        wall=np.median(data['wall_ms'],axis=2)
    assert len(features)==len(records)==len(actions)
    delta=actions-actions[:,0:1]
    err=np.sqrt(np.mean(delta[:,:,:8]**2,axis=(2,3)))
    err32=np.sqrt(np.mean(delta**2,axis=(2,3)))
    splits={key:np.array([i for i,s in enumerate(records) if s['split']==key])
            for key in ('train','validation','test_seen','test_unseen')}
    epsets={k:{records[i]['episode_index'] for i in ix} for k,ix in splits.items()}
    for a in splits:
        for b in splits:
            if a!=b:assert epsets[a].isdisjoint(epsets[b])
    assert all(records[i]['task_index']<8 for k in ('train','validation') for i in splits[k])
    protocol=read(ROOT/'PROTOCOL.json')
    models=fit_routes(features,err,splits['train'],splits['validation'],protocol['ridge_alphas'])
    # Seal fitted models before evaluating either test split.
    dump(out/'FITTED_SELECTORS.json',dict(models=models,train_ids=splits['train'].tolist(),
        validation_ids=splits['validation'].tolist(),protocol_sha256=sha(ROOT/'PROTOCOL.json')))
    costs=wall[splits['validation']].mean(0)
    counts=np.array([300-read(ROOT/'SCHEDULES.json')['budgets'][str(b)]['skipped'] for b in BUDGETS])
    result=dict(sr_measured=False,deployed_latency_measured=False,
        latency_scope='Candidate-only inference; excludes diagnostic features/online routing. No realized dynamic speedup claim.',
        states={k:len(v) for k,v in splits.items()},validation_candidate_costs_ms=costs.tolist(),
        model_choices={k:{a:v[a] for a in ('kind','feature','direction','validation_log_mse') if a in v} for k,v in models.items()},
        splits={})
    choice_rows=[]
    for split in ('test_seen','test_unseen'):
        ix=splits[split];e=err[ix];w=wall[ix]
        episodes=np.array([records[i]['episode_index'] for i in ix])
        part=dict(static={},correlations={},policies=[])
        for j,b in enumerate(BUDGETS):
            part['static'][str(b)]=aggregate(e,w,np.full(len(ix),j),episodes,.005,counts)
            part['static'][str(b)]['mean_rmse32']=float(err32[ix,j].mean())
            part['static'][str(b)]['max_abs']=float(np.abs(delta[ix,j]).max())
            if b:
                part['correlations'][str(b)]={name:correlation([features[i][name] for i in ix],e[:,j])
                    for name in ('probe_score','obs_score','world_score')}
        for tolerance in protocol['error_thresholds']:
            val90=np.quantile(err[splits['validation']],.9,axis=0)
            static_j=int(np.argmin(np.where(val90<=tolerance,costs,np.inf)))
            static=aggregate(e,w,np.full(len(ix),static_j),episodes,tolerance,counts)
            oracle=choose(e,costs,tolerance)
            for route,model in models.items():
                start=time.perf_counter()
                predicted=predict(model,features,ix)
                elapsed=(time.perf_counter()-start)*1000/len(ix)
                chosen=choose(predicted,costs,tolerance)
                if route=='observation':
                    chosen[np.array([features[i]['obs_history_available']==0 for i in ix])]=0
                observed=aggregate(e,w,chosen,episodes,tolerance,counts)
                control=random_control(e,w,chosen,tolerance,episodes)
                part['policies'].append(dict(route=route,tolerance=tolerance,selected=observed,
                    same_budget_random=control,validation_selected_static=static,
                    oracle=aggregate(e,w,oracle,episodes,tolerance,counts),
                    offline_batched_cpu_prediction_ms_per_state=elapsed))
                for sid,c in zip(ix,chosen):
                    choice_rows.append(dict(state_id=int(sid),split=split,route=route,tolerance=tolerance,budget=BUDGETS[c]))
        result['splits'][split]=part
    dump(out/'ANALYSIS.json',result)
    dump(out/'CHOICES.json',choice_rows)
    np.savez(out/'ERRORS.npz',rmse8=err,rmse32=err32,wall_ms=wall)
    lines=['# 动态缓存预算：三条指标路线的离线探索','',
        '本轮使用录制轨迹输入，没有执行候选动作，没有测量 SR。下列耗时仅为候选推理耗时，不含在线特征提取和路由，不能称为动态系统实测加速。','',
        'ACS 与预测器只使用任务 0–7 的训练数据；任务 8–11 不参与本轮拟合。相同任务的训练、验证、测试 episode 分离。所有档位共享第一步全算、第二步前三层全算的前缀，且保持每层预算。','',
        f"数据量：{result['states']}",'']
    for split,part in result['splits'].items():
        lines += [f'## {split} 固定档位','', '|预算|RMSE8|候选耗时 ms|实际层调用|','|---|---:|---:|---:|']
        for b,s in part['static'].items():
            lines.append(f"|{b}|{s['mean_rmse8']:.6f}|{s['candidate_only_wall_ms']:.3f}|{s['mean_layer_calls']:.1f}|")
        lines += ['', '阈值 0.005 下的比较（阈值不是任务成功保证）：','',
            '|路线|RMSE8|超阈值比例|同预算随机 RMSE8|候选耗时 ms|','|---|---:|---:|---:|---:|']
        for p in part['policies']:
            if p['tolerance']!=.005:continue
            s=p['selected'];r=p['same_budget_random']
            lines.append(f"|{p['route']}|{s['mean_rmse8']:.6f}|{s['exceedance']:.3f}|{r['mean_rmse8']:.6f}|{s['candidate_only_wall_ms']:.3f}|")
        lines += ['']
    lines += ['结论需结合全部阈值、每个任务表现、随机分配区间与 episode bootstrap 判断；若预算选择几乎恒定，不能把结果当作动态分配收益。',
        '浅层指标来自当前规划共同前缀的诊断执行；正式部署仍需实现并计时前缀/后缀分段 CUDA Graph，验证编译数值变化和控制开销。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    dump(out/'ANALYSIS_COMPLETE.json',dict(files={f:sha(out/f) for f in
        ['ANALYSIS.json','CHOICES.json','ERRORS.npz','FITTED_SELECTORS.json','REPORT.md']}))
    dump(ROOT/'RESULT.json',dict(attempt=str(out),status='analyzed',report=str(out/'REPORT.md')))
    print('ANALYSIS_COMPLETE',out/'REPORT.md',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out)
