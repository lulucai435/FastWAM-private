"""Success rates use actual executed trajectories; paired task/episode uncertainty."""
import argparse
import numpy as np
from run_common import *

def bootstrap(delta):
    rng=np.random.default_rng(20261026);nt,ne=delta.shape;values=[]
    for _ in range(5000):
        ti=rng.integers(nt,size=nt);ei=rng.integers(ne,size=(nt,ne))
        values.append(delta[ti[:,None],ei].mean())
    return dict(mean_sr_delta=float(delta.mean()),ci95=np.quantile(values,[.025,.975]).tolist())

def analyze(tasks,out):
    p=read(ROOT/'PROTOCOL.json');n=p['episodes_per_task_method'];all_rows={};methods={}
    missing=[]
    for m in COMPARISON_METHODS:
        rows=[]
        for task in tasks:
            for i in range(n):
                row=load_episode(task,m,i)
                if row is None:missing.append([task,m,i])
                else:rows.append(row)
        all_rows[m]=rows
    if missing:
        write(out/'STATUS.json',dict(complete=False,missing_count=len(missing),completed={m:len(rs) for m,rs in all_rows.items()}))
        return False
    full=all_rows['full_cg'];sr={}
    for m,rows in all_rows.items():
        assert [(r['task'],r['episode_id'],r['scene_seed'],r['pair_sha256']) for r in rows]==[(r['task'],r['episode_id'],r['scene_seed'],r['pair_sha256']) for r in full]
        plans=[v for r in rows for v in r['plans']];walls=np.array([v['wall_ms'] for v in plans])
        assert np.isfinite(walls).all() and np.all(walls>0)
        sr[m]=np.array([r['success'] for r in rows],dtype=float).reshape(len(tasks),n)
        methods[m]=dict(episodes=len(rows),successes=int(sr[m].sum()),sr=float(sr[m].mean()),
            per_task=[dict(task=t,successes=int(sr[m][j].sum()),episodes=n,sr=float(sr[m][j].mean())) for j,t in enumerate(tasks)],
            planning_calls=len(plans),mean_model_wall_ms=float(walls.mean()),p50_model_wall_ms=float(np.median(walls)),
            p95_model_wall_ms=float(np.quantile(walls,.95)),
            episode_mean_model_wall_ms=float(np.mean([np.mean([v['wall_ms'] for v in r['plans']]) for r in rows])),
            mean_steps=float(np.mean([r['steps'] for r in rows])),mean_replans=float(np.mean([r['replans'] for r in rows])),
            total_rollout_wall_s=float(sum(r['rollout_wall_s'] for r in rows)),
            total_warmup_s=float(sum(v['warmup_ms'] for v in plans)/1000),
            budget_histogram={str(b):sum(v['budget']==b for v in plans) for b in p['budgets']})
        methods[m]['paired_vs_full']=bootstrap(sr[m]-sr['full_cg'])
        methods[m]['discordant_vs_full']=dict(only_method=int(((sr[m]==1)&(sr['full_cg']==0)).sum()),only_full=int(((sr[m]==0)&(sr['full_cg']==1)).sum()))
    for m in ('dynamic_005','dynamic_003','global25_cg','global75_cg'):
        methods[m]['paired_vs_global50']=bootstrap(sr[m]-sr['global50_cg'])
    result=dict(complete=True,manifest_sha256=sha(ROOT/'MANIFEST.json'),tasks=tasks,
        episodes_per_task_method=n,paired_scenes_verified=True,closed_loop_sr=True,methods=methods,
        frozen_selector_sha256=sha(DYNAMIC/'selector/SELECTOR.json'),
        parent_manifest_sha256=sha(PARENT/'MANIFEST.json'),
        admission_amendment='Known None grasp pose in expert-only admission is logged and skipped; all actual policy failures retained',
        limitations=p['limitations'],timing=p['timing'])
    write(out/'RESULTS.json',result)
    lines=['# FastWAM 全局动态预算闭环评测','',f'{len(tasks)}任务 × {n}个配对episode × 6种方法；真实执行预测动作。','',
        '|方法|成功数/episode|SR|模型推理均值ms|','|---|---:|---:|---:|']
    for m,v in methods.items():lines.append(f"|{m}|{v['successes']}/{v['episodes']}|{v['sr']:.2%}|{v['mean_model_wall_ms']:.3f}|")
    lines+=['','各方法初始观测、actor位姿、指令和动作噪声配对；后续轨迹由各自预测动作决定。',
        '模型耗时包括动态指标和预算选择，排除预热、预处理、仿真和视频编码。完整episode墙钟与预热成本另行保留。',
        '所有任务参与过离线校准；unseen语言不是未见任务。不能仅凭有限样本的SR点估计宣称无损。',
        '配对SR差、任务/episode分层bootstrap区间及每任务结果见RESULTS.json。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write(out/'COMPLETE.json',dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),
        files={f:sha(out/f) for f in ('RESULTS.json','REPORT.md')}))
    return True

def summarize_method(method):
    protocol=read(ROOT/'PROTOCOL.json');n=protocol['episodes_per_task_method']
    rows=[load_episode(t,method,i) for t in protocol['tasks'] for i in range(n)]
    assert all(rows)
    write(ROOT/'results'/method/'RESULTS.json',dict(complete=True,method=method,episodes=len(rows),
        successes=sum(r['success'] for r in rows),sr=float(np.mean([r['success'] for r in rows])),
        mean_model_wall_ms=float(np.mean([v['wall_ms'] for r in rows for v in r['plans']])),
        manifest_sha256=sha(ROOT/'MANIFEST.json'),paired_scenes_verified=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',choices=METHODS);a=p.parse_args()
    if a.method:summarize_method(a.method)
    else:analyze(read(ROOT/'PROTOCOL.json')['tasks'],ROOT/'results/comparison')
