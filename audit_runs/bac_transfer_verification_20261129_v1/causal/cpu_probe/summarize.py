"""Summarize each frozen CPU cohort separately and verify saved arrays along the way."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_text())
def write(p,s):
    t=p.with_suffix('.partial')
    t.write_text(s)
    os.replace(t,p)
def main():
    pilot=read(HERE.parents[2]/'weighted97_shared50_sr_20261129_v1/offline_check/COHORT.json')
    gpu=read(HERE.parent/'PROTOCOL.json')['states']
    arms=['bac_post_bua','author_terminal','matched_plus_step2']
    result={}
    md=['# BAC 作者末步规则的真实观测 CPU 回放','',
        '所有组共享同一真实 CPU FastWAM 图像和文本预填、初始噪声与动作模型权重，并统一使用 8 线程。每个观测以独立生成的原生全模型输出核验动作侧 Full 参考，全部元素必须逐位相同。指标为归一化前 8×14 个动作相对同输入 CPU Full 的平均 RMSE。两组修复每个分支、每个任务的刷新总数相等。单行计一个状态。两个队列部分重叠，各自单独计算。','',
        '| 验证输入 | 已完成 | 任务数 | 原 BAC | 补全末步 | 同量补第 2 步 | 末步比第 2 步更优 |','|---|---:|---:|---:|---:|---:|---:|']
    for name,data,label in [('pilot6',pilot,'先导'),('cohort48',gpu,'与 SCO 冻结输入同口径')]:
        by_task={}
        for r in data:
            key=f"{r['task']}_ep{r['episode_index']}_f{r['frame_index']}"
            p=HERE/f'{key}.json'
            if not p.is_file(): continue
            row=read(p)
            assert row['observation_sha256']==r['observation_sha256'] and row['native_all_fresh_equal']
            assert row['threads']==8 and row['independent_cpu_native_equal'],key
            a=p.with_suffix('.npz')
            assert hashlib.sha256(a.read_bytes()).hexdigest()==row['action_arrays_sha256']
            with np.load(a) as z:
                for arm in arms:
                    err=np.sqrt(np.mean((z[arm][:8].astype(np.float64)-z['native'][:8].astype(np.float64))**2))
                    assert abs(err-row['by_arm'][arm]['rmse8'])<1e-8, (key,arm)
            by_task.setdefault(r['task'],[]).append(row)
        rows=[row for task in by_task.values() for row in task]
        if not rows: continue
        mean={arm:float(np.mean([row['by_arm'][arm]['rmse8'] for row in rows])) for arm in arms}
        wins=sum(row['by_arm'][arms[1]]['rmse8']<row['by_arm'][arms[2]]['rmse8'] for row in rows)
        better=sum(row['by_arm'][arms[1]]['rmse8']<row['by_arm'][arms[0]]['rmse8'] for row in rows)
        result[name]=dict(backend='CPU BF16 eager',count=len(rows),expected=len(data),tasks=len(by_task),mean=mean,terminal_better_than_early=wins,terminal_better_than_original=better,
            per_task={task:{arm:float(np.mean([item['by_arm'][arm]['rmse8'] for item in items])) for arm in arms} for task,items in by_task.items()})
        md += [f"| {label} | {len(rows)}/{len(data)} | {len(by_task)} | {mean[arms[0]]:.6f} | {mean[arms[1]]:.6f} | {mean[arms[2]]:.6f} | {wins}/{len(rows)} |"]
    md += ['','本表只回答当前观测上的动作近似质量。仿真初始场景、后续重规划和成功率由独立闭环实验评估。','']
    write(HERE/'CPU_SUMMARY.json',json.dumps(result,indent=2)+'\n')
    write(HERE/'REPORT_ZH.md','\n'.join(md))
    print('\n'.join(md))
if __name__=='__main__': main()
