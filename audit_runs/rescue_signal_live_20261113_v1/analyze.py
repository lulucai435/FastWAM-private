"""Small-data, grouped exploratory comparisons. These metrics are not rollout SR."""
from collections import defaultdict
import csv
import math
import numpy as np

from rescue_common import ROOT, read, write, sha


def auc(y, score):
    p, n = np.asarray(score)[y], np.asarray(score)[~y]
    if not len(p) or not len(n):return None
    d=p[:,None]-n[None,:]
    return float(np.mean((d>0)+.5*(d==0)))


def average_precision(y, score):
    if not y.any():return None
    total=0.;last=0
    for threshold in sorted(set(score),reverse=True):
        selected=score>=threshold
        found=int(y[selected].sum())
        total+=(found-last)/int(y.sum())*float(y[selected].mean())
        last=found
    return total


def topk_weights(score,k):
    threshold=sorted(score,reverse=True)[k-1]
    above=score>threshold;ties=score==threshold
    return above.astype(float)+ties*(k-int(above.sum()))/int(ties.sum())


def metrics(y,score,groups):
    k=max(1,math.ceil(len(y)*.25));selected=topk_weights(score,k)
    mixed=[]
    for g in sorted(set(groups)):
        keep=np.asarray(groups)==g;a=auc(y[keep],score[keep])
        if a is not None:mixed.append(a)
    return dict(n=len(y),positive=int(y.sum()),auc=auc(y,score),
                average_precision=average_precision(y,score),top25_k=k,
                top25_positive_expected=float(selected@y),
                top25_random_positive_expected=float(k*y.mean()),
                mixed_scene_auc=float(np.mean(mixed)) if mixed else None,
                mixed_scenes=len(mixed))


def fit_predict(x,y,train,test,groups,alpha):
    """Equal weight per training scene; all preprocessing fitted on training only."""
    assert not set(groups[train])&set(groups[test])
    xt=x[train];yt=y[train].astype(float);gt=groups[train]
    weights=np.array([1./np.count_nonzero(gt==g) for g in gt])
    weights*=len(weights)/weights.sum()
    mu=np.average(xt,axis=0,weights=weights)
    sd=np.sqrt(np.average((xt-mu)**2,axis=0,weights=weights))
    sd=np.where(sd>1e-6,sd,1.)
    z=np.clip((xt-mu)/sd,-10,10)/np.sqrt(x.shape[1])
    zs=np.clip((x[test]-mu)/sd,-10,10)/np.sqrt(x.shape[1])
    base=np.average(yt,weights=weights);w=np.sqrt(weights)
    zw=z*w[:,None]
    coef=np.linalg.solve(zw@zw.T+alpha*np.eye(len(zw)),(yt-base)*w)
    return base+zs@zw.T@coef


def family_matrices(records):
    keys=dict(time_history=['time_history'],
              action_history=['time_history','proprio','proprio_delta','previous_motion'],
              early_action=['time_history','proprio','proprio_delta','previous_motion',
                            'prefix19','motion8','cached_convergence','plan_revision'])
    keys['early_action_world']=keys['early_action']+['denoise_action','temporal_action','world_reliance',
                                                  'world_raw','world_action_ratio']
    keys['early_action_hidden']=keys['early_action']+['denoise_hidden','temporal_hidden']
    keys['early_action_embedding']=keys['early_action']+['world_embedding','world_embedding_delta']
    keys['action_history_world']=keys['action_history']+['world_raw','world_action_ratio','world_embedding','world_embedding_delta']
    keys['early_action_pixels']=keys['early_action']+['visual_change']
    return {name:np.stack([np.concatenate([r[k].reshape(-1) for k in kk]) for r in records]) for name,kk in keys.items()},keys


def evaluate(rows,records,alpha):
    y=np.array([r['delta_sr']>0 for r in rows],bool)
    groups=np.array([r['group'] for r in rows]);tasks=np.array([r['task'] for r in rows])
    matrices,keys=family_matrices(records)
    results={};predictions={}
    for split,folds in [('scene',groups),('task',tasks)]:
        results[split]={};predictions[split]={}
        for name,x in matrices.items():
            scores=np.zeros(len(y));fold_log=[]
            for f in sorted(set(folds)):
                test=folds==f;train=~test
                scores[test]=fit_predict(x,y,train,test,groups,alpha)
                fold_log.append(dict(held_out=f,train_groups=sorted(set(groups[train])),test_groups=sorted(set(groups[test]))))
            results[split][name]=dict(**metrics(y,scores,groups),dimensions=x.shape[1],folds=fold_log)
            predictions[split][name]=scores.tolist()
        for name,scores in [('first_plan',np.array([r['index']==0 for r in rows],float)),
                            ('first_two_plans',np.array([r['index']<2 for r in rows],float)),
                            ('random_expectation',np.zeros(len(rows)))]:
            results[split][name]=metrics(y,scores,groups)
            predictions[split][name]=scores.tolist()
    scalar={}
    scalar_keys=['denoise_action','temporal_action','world_reliance','world_raw','world_action_ratio',
                 'cached_convergence','plan_revision','motion8','previous_motion','visual_change']
    for key in scalar_keys:
        for j in range(records[0][key].size):
            name=f'{key}_{j}';x=np.array([r[key].reshape(-1)[j] for r in records])
            # A fixed larger-is-higher priority hypothesis; no post-hoc sign flip.
            scalar[name]=metrics(y,x,groups)
    return dict(results=results,predictions=predictions,scalar_descriptive=scalar,feature_groups=keys)


def main():
    complete=read(ROOT/'features/COMPLETE.json')
    assert complete['snapshot_sha256']==sha(ROOT/'SNAPSHOT.json')
    for p,h in complete['receipts'].items():assert sha(p)==h
    labels=read(ROOT/'LABELS.json')['rows'];records=[];gates=[]
    for row in labels:
        p=ROOT/'features'/row['state_id'];gate=read(p/'COMPLETE.json')
        assert sha(p/'FEATURES.npz')==gate['features_sha256'];gates.append(gate)
        with np.load(p/'FEATURES.npz',allow_pickle=False) as raw:
            records.append({k:raw[k].copy() for k in raw})
    spec=read(ROOT/'SPEC.json')
    result=evaluate(labels,records,spec['alpha'])
    result.update(snapshot=read(ROOT/'SNAPSHOT.json'),labels=labels,
                  max_replay_rmse=max(g['replay_rmse'] for g in gates),
                  exact_replay_count=sum(g['exact_replay'] for g in gates),
                  caveat='Exploratory selected-state ranking, not online success rate; no harmful single-step examples yet')
    out=ROOT/'results';out.mkdir(exist_ok=True)
    write(out/'RESULTS.json',result)
    with (out/'PAIRED_STATES.csv').open('w') as f:
        names=['task','scene','index','delta_sr','low_success','high_success']
        extra=['time_history','denoise_action','temporal_action','world_reliance','world_raw',
               'world_action_ratio','cached_convergence','plan_revision','motion8','visual_change']
        feature_names=[f'{k}_{j}' for k in extra for j in range(records[0][k].size)]
        w=csv.DictWriter(f,fieldnames=names+feature_names);w.writeheader()
        for row,rec in zip(labels,records):
            w.writerow({**{k:row[k] for k in names},**{f'{k}_{j}':float(v) for k in extra for j,v in enumerate(rec[k].reshape(-1))}})
    def fmt(v):return '-' if v is None else f'{v:.3f}'
    lines=['# 救回样本上的世界—动作信号探索','',
           f"冻结 {len(labels)} 个单次预算干预配对，{sum(r['delta_sr']>0 for r in labels)} 个救回，来自 {len(set(r['group'] for r in labels))} 个场景。",'',
           '每个配对只有一次 plan 预算不同，之前输入、动作、预算相同，之后预设预算相同。连续两次升预算与全97的结果单独保留，不拆成两个独立正例。',
           '特征在当前完整97/165动作算出之前落盘。只使用当前观测、历史动作/机器人状态，以及共同33次层计算中的信息。世界信号来自WAM真实KV和世界读取投影；没有把图像差分称作WAM表征。','',
           '以下为事后选中场景上的交叉验证；整场景/整任务留出，标准化和拟合仅用训练组。固定岭参数10，场景等权，列数归一化。没有独立确认集，不是新策略SR。','',
           '|方法|留场景AUC|留任务AUC|留任务前25%救回数（期望）|混合标签场景内AUC|',
           '|---|---:|---:|---:|---:|']
    for name in result['results']['task']:
        a=result['results']['scene'][name];b=result['results']['task'][name]
        lines.append(f"|{name}|{fmt(a['auc'])}|{fmt(b['auc'])}|{fmt(b['top25_positive_expected'])}/{b['top25_k']}|{fmt(b['mixed_scene_auc'])}|")
    lines+=['','前25%指标只是在已测试状态中离线排序，并非rollout在线分配；相同分数随机打破平局计算期望，避免按样本顺序偏置。',
            f"离线eager复算与原compiled动作的最大状态RMSE为 {result['max_replay_rmse']:.6f}，精确相等 {result['exact_replay_count']}/{len(labels)}。容差门通过不等于位级复现，部署前需验证编译版信号。",'',
            '限制：只5个正例、历史结果筛选场景、找到第一个成功窗口即停止、尚无单次升预算反而失败的样本。AUC不能证明可部署或总体SR提升。原始标量的排序为描述性探索，不能将选出的最高项当作独立验证。',
            '后续首先检查世界增量是否稳定超过位置/动作对照，并针对新场景验证冻结规则；继续补充原97成功场景的升预算干预。']
    (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    write(out/'COMPLETE.json',dict(results_sha256=sha(out/'RESULTS.json'),snapshot_sha256=sha(ROOT/'SNAPSHOT.json'),
                                 code_sha256=sha(Path(__file__))))
    print('\n'.join(lines),flush=True)


if __name__=='__main__':
    from pathlib import Path
    main()
