from common import ROOT,read,write,sha,cases,episode_path

def analyze():
 rows=[]
 for c in cases('hanging_mug'):
  p=episode_path('hanging_mug','search',c['case_id']) if c['execution']=='new' else __import__('pathlib').Path(c['source_intervention']['path'])
  r=read(p) if p.exists() else None
  rows.append(dict(scene=c['scene_id'],case_id=c['case_id'],arm=c['name'],plans1=c['window_plan_numbers1'],execution=c['execution'],complete=r is not None,success=r['success'] if r else None,high_plans=r['high_plans'] if r else None,total_plans=r['replans'] if r else None,mean_calls=r['mean_layer_calls'] if r else None,video=r['video_path'] if r else None,source=str(p)))
 arms={}
 for x in rows:
  a=arms.setdefault(x['arm'],dict(completed=0,success=0,total=0));a['total']+=1
  if x['complete']:a['completed']+=1;a['success']+=int(x['success'])
 result=dict(completed=sum(r['complete'] for r in rows),declared=len(rows),new_completed=sum(r['complete'] and r['execution']=='new' for r in rows),reused=sum(r['execution']=='reused' for r in rows),rows=rows,arms=arms)
 write(ROOT/'results/RESULTS.json',result)
 lines=['# 相似度下降起点：提前升级与平稳位置对照','','复用4条已核验固定97失败基线和完整相似度，无需重跑。原低谷实验20条干预均失败。新规则在当前轮结果前冻结，但属于受到旧实验启发的开发实验。','',f"完成 {result['completed']}/24（新运行 {result['new_completed']}/23，复用 {result['reused']}）。",'', '|场景|方案|升级plan（从1起）|来源|结果|实际高预算次数|总plan|','|---|---|---|---|---|---|---|']
 for r in rows:
  outcome=('救回' if r['success'] else '仍失败') if r['complete'] else '待运行'
  lines.append(f"|{r['scene']}|{r['arm']}|{r['plans1']}|{r['execution']}|{outcome}|{r['high_plans']}|{r['total_plans']}|")
 lines+=['','相同场景比较1次、3次、持续到原低谷三种长度，各有同长度的高相似度平稳段对照。持续窗口长度因场景而异（4/7/10次），并非跨场景统一计算量。平稳段在更早阶段，无法排除操作阶段影响。', '',
 '下降起点：在原低谷之前12次plan内找最高值，随后首次下降至少0.005。平稳段：位于起点前，均值至少比起点高0.005，范围不超过0.015，相邻差不超过0.006，选满足条件的最近同长度窗口。', '',
 '窗口由固定97基线离线回溯得到；实际升级后的相似度没有在线监控，因此持续到原低谷是固定窗口，不是在线自适应退出。若提前成功，报告实际高预算次数；不把预定次数当实际成本。', '',
 '[选窗数值](../SELECTION.json) · [选窗曲线](../onset_windows.png)']
 (ROOT/'results/REPORT_ZH.md').write_text('\n'.join(lines)+'\n');return result
if __name__=='__main__':analyze()
