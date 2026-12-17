"""Only complete seven-arm blocks enter the statistics."""
import math
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from common import SKILLS, PILOT, ROOT, START, ARMS, read, receipt, validate

def compact(e):
    validate(e)
    return dict(indices=[p["planning_index"] for p in e["plans"] if p["budget"]>68],wall=e["rollout_wall_s"],warm=e["warmup_ms"],ok=int(e['success']),entry=any(p['decision']['eligible'] for p in e['plans']),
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
    groups={t:[] for t in START}
    count=pilot=0
    lines=[]
    files=set((ROOT/'runs').glob('*/*/episodes/*.json'))
    for t,rows in groups.items():
        pp='未完成'
        for i in [PILOT,*range(100)]:
            paths={a:receipt(a,t,i) for a in ARMS}
            n=sum(p in files for p in paths.values())
            if i==PILOT: pilot+=n
            else: count+=n
            if n!=len(ARMS): continue
            r={}
            for a,p in paths.items():
                e=read(p)
                assert (e['task'],e['arm'],e['episode_id'])==(t,a,i)
                r[a]=compact(e)
            if i==PILOT:
                pp='已触发' if r['fixed68']['entry'] else '未触发'
            else: rows.append(r)
        lines+=['',f'## {t} · 检查场景{pp} · 正式配对 {len(rows)}/100','']
        if not rows: continue
        lines+=['|组|成功|入窗|高档轮数|刷新/轮|模型 ms/轮|选档 ms/轮|预热秒/条|总秒/条|回退条数|',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for a in ARMS:
            def total(k): return sum(r[a][k] for r in rows)
            vals=[a,total('ok'),total('entry'),total('high')]
            vals.extend(f'{total(k)/total("n"):.2f}' for k in ('calls','model','selector'))
            vals.extend([round(total('warm')/1000/len(rows),2),round(total('wall')/len(rows),2),total('fallback')])
            lines+=['|'+'|'.join(map(str,vals))+'|']
        short=sum(r['local300']['high']-r['random300']['high'] for r in rows)
        overlap=sum(len(set(r['local300']['indices'])&set(r['random300']['indices'])) for r in rows)
        lines+=['',f'随机组少算 {short} 轮，与局部 300 时间索引重合 {overlap} 轮。']
        if t in SKILLS['handover']:
            lines+=['','接收手单独持物 / 交接前落回支撑（代理标志）','']
            lines.extend(f"- {a} {sum(r[a]['transfer'] for r in rows)} / {sum(r[a]['drop'] for r in rows)}" for a in ARMS)
        for b in ('fixed68','random300'): lines+=['',compare([rows],'local300',b)]
    for skill,tasks in SKILLS.items():
        gs=[groups[t] for t in tasks]
        if not all(gs): continue
        lines+=['',f'## {skill} 任务等权 SR','']
        for a in ARMS:
            sr=np.mean([np.mean([r[a]['ok'] for r in g]) for g in gs])
            lines.append(f'- {a} {100*sr:.2f}%')
        if all(len(g)==100 for g in gs):
            for b in ('fixed68','random300'): lines+=['',compare(gs,'local300',b)]
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%F %T')
    head=['# FastWAM V2 完整技能区间','',f'北京时间 {stamp}，独立检查 {pilot}/70 条，正式评测 {count}/7000 条，完整七组 {sum(map(len,groups.values()))}/1000 个初态。','',
          '仅统计七组均通过校验的正式初态，包含未触发的轨迹。检查场景编号为 100，不计入正式 SR。未完成时仅作进度观察。']
    import os
    tmp=ROOT/f'progress-{os.getpid()}.tmp'
    tmp.write_text('\n'.join(head+lines)+'\n')
    tmp.replace(ROOT/'PROGRESS_ZH.md')
    return count

if __name__=='__main__':
    while report()<7000 and '--watch' in sys.argv:
        time.sleep(300)
