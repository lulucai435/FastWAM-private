"""Incrementally summarize pairs by native task and record actual submodule work."""
from collections import defaultdict
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from common import ARMS, ROOT, cases, load_episode, protocol, write


def report():
    out=ROOT/'results'
    out.mkdir(exist_ok=True)
    with (out/'report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        tasks=protocol()['tasks']
        groups=defaultdict(dict)
        raw={a:0 for a in ARMS}
        for task in tasks:
            for c in cases(task):
                r=load_episode(task,c['case_id'],artifacts=False)
                if r is not None:
                    groups[(task,c['scene_id'])][c['arm']]=r
                    raw[c['arm']]+=1
        pairs={k:v for k,v in groups.items() if set(v)==set(ARMS)}
        for v in pairs.values():
            assert len({r['pair_sha256'] for r in v.values()})==1
            assert len({r['plans'][0]['input_sha256'] for r in v.values()})==1
        lines=['# 完整 BAC 与原版 FastWAM 闭环 SR','',
               f'已落盘 {sum(raw.values())}/200 条轨迹，形成 {len(pairs)}/100 个完整对照场景。',
               '两组共用现有 ACS97 实验冻结的同一初始 RGB、本体状态、原生场景、指令及随机数状态。','',
               '| 方法 | 已完成 | 配对成功/场景 | 每 plan 模型 ms | 每 plan 重算子模块数（联合注意力 / 文本注意力 / FFN） |',
               '|---|---:|---:|---:|---|']
        summary={}
        kinds=('joint_attention','context_attention','ffn')
        for a in ARMS:
            rows=[v[a] for v in pairs.values()]
            np=sum(r['replans'] for r in rows)
            work={k:sum(r['total_refreshed_by_kind'][k] for r in rows)/np for k in kinds} if np else {}
            latency=sum(r['total_selection_and_model_ms'] for r in rows)/np if np else None
            successes=sum(r['success'] for r in rows)
            summary[a]=dict(completed=raw[a],paired_success=successes,paired_scenes=len(rows),
                            model_ms_per_plan=latency,submodules_per_plan=work)
            l=f'{latency:.2f}' if np else '—'
            w=' / '.join(f'{work[k]:.2f}' for k in kinds) if np else '—'
            lines.append(f'| {a} | {raw[a]} | {successes}/{len(rows)} | {l} | {w} |')
        lines.extend(['','Full300 采用原版 eager 推理，每次 plan 执行 300 个完整层。三个子模块的计算成本各异，延迟直接测量同步的模型调用，排除预热与记录开销。','',
                      '| 任务 | 配对场景 | Full300 成功 | BAC75 成功 |','|---|---:|---:|---:|'])
        for t in tasks:
            v=[p for (task,_),p in pairs.items() if task==t]
            lines.append(f'| {t} | {len(v)} | {sum(p["full300"]["success"] for p in v)} | {sum(p["bac75"]["success"] for p in v)} |')
        write(out/'RESULTS.json',dict(completed=sum(raw.values()),target=200,paired=len(pairs),arms=summary))
        # Unique per process, even when workers are on separate nodes with shared storage.
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile('w',dir=out,delete=False) as tmp:
            tmp.write('\n'.join(lines)+'\n')
        os.replace(tmp.name,out/'REPORT_ZH.md')
    dashboard=ROOT.parent/'report.py'
    if dashboard.exists():
        subprocess.run([sys.executable,'-B',str(dashboard)],check=True)


if __name__=='__main__':
    report()
