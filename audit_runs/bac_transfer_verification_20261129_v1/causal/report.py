"""Verify all saved actions and summarize the finished held-out GPU intervention."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    protocol=read(ROOT/'PROTOCOL.json')
    summary=read(ROOT/'SUMMARY.json')
    assert summary['complete'] and summary['states']==48
    direct=[]
    delta=abs(read(ROOT/'runtime/MODEL.json')['deltas'][-1])
    rows=[]
    for s in protocol['states']:
        p=ROOT/'responses'/f"{s['task']}_{s['episode_index']}_{s['frame_index']}.json"
        r=read(p)
        assert sha(p.with_suffix('.npz'))==r['actions_sha256'] and s['observation_sha256']==r['input_sha256'] and sha(ROOT/'PROTOCOL.json')==r['config_sha256'] and r['all_refresh_bit_equal']
        with np.load(p.with_suffix('.npz')) as data:
            for name in protocol['arms']:
                d=data[name][:8].astype(np.float64)-data['native'][:8].astype(np.float64)
                assert abs(np.sqrt((d*d).mean())-r[name]['rmse8'])<1e-8
            old=data['bac_post_bua'][:8].astype(np.float64)
            new=data['author_terminal'][:8].astype(np.float64)
            full=data['native'][:8].astype(np.float64)
            correction=old-new
            total_error=old-full
            direct.append((delta*r['bac_post_bua']['terminal_local_velocity_rmse8'],
                           float(np.sqrt(np.mean(correction**2))),
                           float(np.vdot(correction,total_error)/(np.linalg.norm(correction)*np.linalg.norm(total_error)))))
        rows.append(r)
    tasks=defaultdict(list)
    for r in rows: tasks[r['task']].append(r)
    assert set(map(len,tasks.values()))=={3} and len(tasks)==16
    m=lambda arm,group: float(np.mean([r[arm]['rmse8'] for r in group]))
    names={'bac_post_bua':'旧移植 BAC75，BUA 后',
           'author_terminal':'映射作者规则，末步全刷',
           'matched_plus_step2':'相同分支额外刷在第 2 步',
           'move_all_to_terminal':'维持原逐分支额度，挪到末步全刷',
           'matched_move_all_to_step2':'维持原逐分支额度，挪到第 2 步',
           'move_l3_terminal':'仅第 3 层挪到末步',
           'matched_move_l3_step2':'仅第 3 层挪到第 2 步',
           'shared97_branch':'共享 97 的刷新位置，缓存三个分支',
           'shared97_whole':'共享固定 97，缓存整层残差'}
    stats={}
    lines=['# 48 个真实留出观测上的 BAC 末步消融','',
       '在单张 H100 上，用发布权重、真实 RGB、任务文本、本体状态和保存的动作噪声运行 FastWAM。16 个任务各取一个留出 episode、三个固定观测。每个输入的原生 Full、替换动作循环的 Full 和 900 个分支全部刷新的 BAC 均逐位相同。下表中的误差均为前 8×14 个归一化动作对本状态 Full 的 RMSE。','',
       '| 执行表 | 每 plan 刷新子模块数 | 平均 RMSE | P90 |','|---|---:|---:|---:|']
    for name in protocol['arms']:
        calls=[protocol['schedule_counts'][t][name]['calls'] for t in tasks]
        if name=='shared97_whole': calls=[k*3 for k in calls]
        counts=f'{min(calls)}–{max(calls)}' if min(calls)!=max(calls) else str(calls[0])
        stats[name]=dict(measured_tasks=16,rmse8=m(name,rows),per_task={t:m(name,g) for t,g in tasks.items()})
        assert abs(stats[name]['rmse8']-summary['by_arm'][name]['mean_rmse8'])<1e-12
        lines.append(f"| {names[name]} | {counts} | {m(name,rows):.6f} | {summary['by_arm'][name]['p90_rmse8']:.6f} |")
    lines+=['','## 配对判断','']
    for aa,bb in [('author_terminal','bac_post_bua'),('author_terminal','matched_plus_step2'),
                  ('move_all_to_terminal','matched_move_all_to_step2'),('move_l3_terminal','matched_move_l3_step2')]:
        prs=sum(r[aa]['rmse8']<r[bb]['rmse8'] for r in rows)
        pt=sum(m(aa,g)<m(bb,g) for g in tasks.values())
        lines.append(f'- {names[aa]}相对{names[bb]}，{prs}/48 个观测的误差降低，按任务平均为 {pt}/16。')
    predicted,actual,alignment=np.asarray(direct).T
    lines+=['','## 末步积分误差与动作改变量','',
        f'旧移植表与末步补刷表的前九步完全相同。两者在同一末步输入上，按步长预测的直接改变量（|Δσ| × 旧表的末步速度 RMSE）均值为 {predicted.mean():.6f}，实际前 8 个输出动作在两张表间的 RMSE 均值为 {actual.mean():.6f}，跨 48 个观测的相关系数为 {np.corrcoef(predicted,actual)[0,1]:.6f}。BF16 的乘加与舍入会产生微小偏差。末步改动量与旧表相对原版的总误差向量之间，逐状态余弦均值为 {alignment.mean():.6f}。这些同输入数据直接量化了旧表在末步引入的误差；其他模型或预算档位上的误差需分别评估。']
    lines+=['','补刷末步和补刷第 2 步的对照使用完全相同的额外分支次数。额外刷新后该样本下的子模块调用数上升，维持原配额的换位组则保持原表的逐分支调用次数。只移动末步第 3 层的实验检验了单层修补；同步复用同一共享 97 位置的两个执行器用于检验缓存粒度。','',
    '本轮使用 eager BF16，一次保存观测对应一次推理，所得数据不包含实际控制成功率或 CUDA Graph 时延。每任务只有一条验证轨迹。闭环 SR 由独立的配对实验测量。','',
    '[逐臂统计](SUMMARY.json) · [冻结协议](PROTOCOL.json) · [逐观测动作和收据](responses) · [SCO 作业](jobs/job_verified.json)']
    (ROOT/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    (ROOT/'PER_TASK.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__': main()
