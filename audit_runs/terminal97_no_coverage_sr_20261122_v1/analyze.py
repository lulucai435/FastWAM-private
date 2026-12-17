"""All120 paired outcomes, including regressions; missing never means failed."""
import argparse,csv
from run_common import ROOT,METHODS,read,write,sha,baseline,episode_path,load_episode

def analyze(final=False):
 rows=[];tasks=read(ROOT/'PROTOCOL.json')['tasks'];method=METHODS[0]
 for task in tasks:
  for i in range(10):
   b=baseline(task,i);p=episode_path(task,method,i)
   r=load_episode(task,method,i) if final else (read(p) if p.exists() else None)
   if r is not None:
    assert r['manifest_sha256']==sha(ROOT/'MANIFEST.json') and r['pair_sha256']==b['pair_sha256']
    assert r['replans']==len(r['plans'])>0 and all(x['layer_calls']==97 for x in r['plans'])
   transition='pending' if r is None else ('both_success' if b['success'] and r['success'] else 'rescued' if r['success'] else 'regressed' if b['success'] else 'both_fail')
   rows.append(dict(task=task,scene=i,old97_success=b['success'],new97_success=None if r is None else r['success'],transition=transition,new_replans=None if r is None else r['replans'],new_planning_ms=None if r is None else sum(q['wall_ms'] for q in r['plans']),record=str(p),video='' if r is None else r['video_path']))
 done=[r for r in rows if r['new97_success'] is not None]
 summary=dict(status='complete' if len(done)==120 else 'partial',completed=len(done),total=120,new_successes=sum(r['new97_success'] for r in done),old_successes_on_completed=sum(r['old97_success'] for r in done),old_successes_all120=sum(r['old97_success'] for r in rows),rescued=sum(r['transition']=='rescued' for r in done),regressed=sum(r['transition']=='regressed' for r in done),new_sr_completed=None if not done else sum(r['new97_success'] for r in done)/len(done),rows=rows)
 assert summary['old_successes_all120']==102
 if final:assert len(done)==120
 write(ROOT/'results/RESULTS.json',summary)
 with (ROOT/'results/PAIRED_OUTCOMES.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 text=['# 固定97取消逐步覆盖约束：成功率对照','',f"完成 {len(done)}/120。旧固定97完整基线102/120（85%）。新方案在已完成场景成功{summary['new_successes']}，同一子集旧方案成功{summary['old_successes_on_completed']}；救回{summary['rescued']}，退化{summary['regressed']}。未完成项不计失败。",'', '固定相同12任务各10初始场景、相同模型和seed42。只改变离线执行表：每步重算层数30/3/0/0/4/2/22/6/0/30；每个plan均97，无动态升级。旧表为30/3/1/1/1/3/22/5/1/30。','', '旧97是历史对照；逐场景核对初始图像/机器人/actor哈希、指令、随机状态；不把跨运行时间直接当作严格加速比。本数据是已探索的开发场景，不是独立泛化评测。','', '|任务|完成|新97成功|同子集旧97成功|救回|退化|','|---|---:|---:|---:|---:|---:|']
 for t in tasks:
  q=[r for r in done if r['task']==t]
  text.append(f"|{t}|{len(q)}/10|{sum(r['new97_success'] for r in q)}|{sum(r['old97_success'] for r in q)}|{sum(r['transition']=='rescued' for r in q)}|{sum(r['transition']=='regressed' for r in q)}|")
 text+=['','[逐场景结果](PAIRED_OUTCOMES.csv)；视频路径在CSV中。']
 (ROOT/'results/REPORT_ZH.md').write_text('\n'.join(text)+'\n')
 return summary
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');a=p.parse_args();s=analyze(a.final);print({k:v for k,v in s.items() if k!='rows'})
