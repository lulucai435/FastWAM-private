from pathlib import Path
from common import ROOT,read,write,cases,episode_path

def analyze():
 rows=[]
 for c in cases('hanging_mug'):
  p=episode_path('hanging_mug','search',c['case_id']) if c['execution']=='new' else Path(c['source_intervention']['path'])
  r=read(p) if p.exists() else None
  rows.append(dict(scene=c['scene_id'],execution=c['execution'],complete=r is not None,success=r['success'] if r else None,high_plans=r['high_plans'] if r else None,total_plans=r['replans'] if r else None,mean_calls=r['mean_layer_calls'] if r else None,video=r['video_path'] if r else None))
 result=dict(completed=sum(r['complete'] for r in rows),declared=4,new_completed=sum(r['complete'] and r['execution']=='new' for r in rows),new_rescues=sum(r['success'] is True and r['execution']=='new' for r in rows),rows=rows)
 write(ROOT/'results/RESULTS.json',result)
 lines=['# 挂杯子：统一第12～14次plan升级','','全部场景统一第12、13、14次plan用165，其余97。原固定97均失败。scene2复用上一轮成功结果；本轮补测scene1、8、9。初始条件、模型、预算表保持配对；升级前输入与动作逐plan匹配基线。','',f"完成 {result['completed']}/4（本轮新运行 {result['new_completed']}/3）。",'', '|场景|升级位置|来源|结果|实际升级次数|总plan数|平均调用|','|---|---|---|---|---|---|---|']
 for r in rows:
  outcome=('救回' if r['success'] else '仍失败') if r['complete'] else '待运行'
  lines.append(f"|{r['scene']}|12～14|{r['execution']}|{outcome}|{r['high_plans']}|{r['total_plans']}|{r['mean_calls']}|")
 lines+=['','scene2是选定窗口的发现样本，不算独立验证；scene1/8/9用于检验同一窗口是否跨初始场景有效。四条均来自已暴露的失败开发场景，不能当作总体SR。每个执行完整窗口的轨迹增加204次fresh block计算，总调用还取决于轨迹长度。']
 for r in rows:
  if r['video']:lines.append(f"\n[scene {r['scene']} 视频]({r['video']})")
 (ROOT/'results/REPORT_ZH.md').write_text('\n'.join(lines)+'\n');return result
if __name__=='__main__':analyze()
