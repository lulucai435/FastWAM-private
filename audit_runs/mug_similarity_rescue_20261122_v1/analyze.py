from common import ROOT,read,write,sha,cases,episode_path

def analyze():
 rows=[]
 for c in cases('hanging_mug'):
  p=episode_path('hanging_mug','search',c['case_id'])
  r=read(p) if p.exists() else None
  rows.append(dict(scene=c['scene_id'],case_id=c['case_id'],arm=c['name'],plans1=c.get('window_plan_numbers1',[]),complete=r is not None,success=r['success'] if r else None,high_plans=r['high_plans'] if r else None,total_plans=r['replans'] if r else None,mean_calls=r['mean_layer_calls'] if r else None,video=r['video_path'] if r else None,source=str(p)))
 result=dict(selected=(ROOT/'SELECTION_COMPLETE.json').exists(),completed=sum(r['complete'] for r in rows),declared=len(rows),maximum=24,rows=rows)
 write(ROOT/'results/RESULTS.json',result)
 lines=['# 挂杯失败轨迹：相似度低谷升预算测试','','原120场景中固定97失败的挂杯scene1/2/8/9。先复现固定97，再离线计算各plan原始残差相似度；按已冻结规则选择窗口，全部窗口运行，不按成败追加。Full300扫描是离线诊断开销，不是在线免费信号。','',f"当前完成 {result['completed']}/{result['declared']} 个已声明rollout，最终最多24个。",'', '|场景|方案|升级plan（从1起）|结果|实际升级次数|总plan|平均调用|','|---|---|---|---|---|---|---|']
 for r in rows:
  outcome=('成功' if r['success'] else '失败') if r['complete'] else '待运行'
  lines.append(f"|{r['scene']}|{r['arm']}|{r['plans1']}|{outcome}|{r['high_plans']}|{r['total_plans']}|{r['mean_calls']}|")
 if (ROOT/'SELECTION_COMPLETE.json').exists():lines+=['','[选窗规则及数值](../SELECTION.json)','![基线逐plan相似度](../scan/similarity_curves.png)']
 lines+=['','这些是已知失败开发场景上的离线选窗实验，不能当作总体SR或已部署动态预算的结果。每个高预算plan增加68次计算；实际提前成功会改变轨迹总长度。']
 (ROOT/'results/REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
 return result
if __name__=='__main__':analyze()
