"""Only complete five-arm blocks enter the statistics."""
import math
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from common import ROOT, START, ARMS, read, receipt, validate

def compact(e):
    validate(e)
    return dict(ok=int(e['success']),entry=any(p['decision']['eligible'] for p in e['plans']),
        transfer=e['terminal']['receiver_only_lifted'],drop=e['terminal']['drop_before_transfer'],
        high=sum(p['budget']>68 for p in e['plans']),n=e['replans'],calls=e['total_layer_calls'],
        model=e['total_planning_ms'],selector=e['total_selector_ms'],fallback=e['numerical_fallback'])

def compare(groups,a,b):
    rng=np.random.default_rng(1216)
    gain=loss=0
    means=[]
    draws=[]
    for g in groups:
        x=np.array([r[a]['ok']-r[b]['ok'] for r in g])
        gain+=int(sum(x>0))
        loss+=int(sum(x<0))
        means.append(x.mean())
        draws.append(rng.choice(x,(10000,len(x))).mean(axis=1))
    n=gain+loss
    p=min(1,2*sum(math.comb(n,k) for k in range(min(gain,loss)+1))/2**n)
    lo,hi=np.percentile(np.mean(draws,axis=0)*100,[2.5,97.5])
    return f'{a} 相对 {b} 的 SR 差为 {100*np.mean(means):+.2f} 个百分点，95% 区间 [{lo:.2f}, {hi:.2f}]，救回 {gain}，退化 {loss}，双侧精确 McNemar p={p:.4g}。'

def report():
    groups=[]
    count=0
    lines=[]
    for task in START:
        rows=[]
        groups.append(rows)
        for i in range(100):
            paths={a:receipt(a,task,i) for a in ARMS}
            n=sum(p.exists() for p in paths.values())
            count+=n
            if n==5:
                row={}
                for a,p in paths.items():
                    e=read(p)
                    assert (e['task'],e['episode_id'],e['arm'])==(task,i,a)
                    row[a]=compact(e)
                rows.append(row)
        lines.extend([f'## {task} 已配对 {len(rows)}/100',''])
        if not rows:
            continue
        lines+=['|组别|成功|进入窗口|接收手单持|交接前落回支撑|高档轮数合计|层/轮|模型 ms/轮|选档 ms/轮|回退条数|',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for a in ARMS:
            def total(k):
                return sum(r[a][k] for r in rows)
            vals=[total(k) for k in ('ok','entry','transfer','drop','high')]
            vals.extend(f'{total(k)/total("n"):.3f}' for k in ('calls','model','selector'))
            lines.append('|'+a+'|'+'|'.join(map(str,vals))+'|'+str(total('fallback'))+'|')
        missed=sum(r['local300']['high']-r['random300']['high'] for r in rows)
        lines+=['',f'随机组因提前结束少执行 {missed} 轮高档。','',compare([rows],'local300','fixed68'),'',compare([rows],'local300','random300'),'']
    if all(groups):
        lines+=['## 两任务等权','']
        for a in ARMS:
            sr=np.mean([np.mean([r[a]['ok'] for r in g]) for g in groups])
            lines+=[f'- {a} 为 {100*sr:.2f}%']
        lines+=['',compare(groups,'local300','fixed68'),'',compare(groups,'local300','random300'),'']
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%F %T')
    head=['# Clean 交接技能预算实验','',f'北京时间 {stamp} 已落盘 {count}/1000 条，完整五组 {sum(map(len,groups))}/200 个初态。','',
          '只统计五组均通过校验的初态，包括未触发的轨迹。以环境原生成功为主指标。首个单手离桌至少 2 cm 后的首次悬空双手接触触发加算，双手接触中断即停，最多连续三轮。随机组沿用同初态 local300 的实际窗口长度，允许重叠。','',
          '接收手单持指进入后在规划边界或终帧观察到另一手单独接触且悬空至少 2 cm。落回支撑也仅在进入后检查。两者均为事件代理，可能先掉再接。区间按任务内配对重采样一万次，未完成时仅作进度观察。','']
    tmp=ROOT/'PROGRESS_ZH.md.tmp'
    tmp.write_text('\n'.join(head+lines))
    tmp.replace(ROOT/'PROGRESS_ZH.md')
    return count

if __name__=='__main__':
    while report()<1000 and '--watch' in sys.argv:
        time.sleep(120)
