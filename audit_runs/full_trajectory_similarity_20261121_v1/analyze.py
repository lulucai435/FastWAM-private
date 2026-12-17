import json,csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
rows=[]
for p in sorted((ROOT/'states').glob('*/COMPLETE.json')):
 d=json.loads((p.parent/'METRICS.json').read_text());s=d['state'];m=d['metrics']
 rows.append(dict(task_index=s['task_index'],episode_index=s['episode_index'],plan=s['plan_index'],frame=s['frame_index'],expected_plans=s['plans_in_episode'],score97=m['terminal_plain_b97']['score'],score165=m['global50']['score'],gain=d['gain'],rmse97=m['terminal_plain_b97']['errors']['rmse8'],rmse165=m['global50']['errors']['rmse8'],rmse_improvement=d['rmse_improvement']))
assert len(rows)==457
summary=[]
for eid in sorted({r['episode_index'] for r in rows}):
 rr=sorted([r for r in rows if r['episode_index']==eid],key=lambda r:r['plan']);f=rr[0]
 assert len(rr)==f['expected_plans'] and [r['plan'] for r in rr]==list(range(1,len(rr)+1))
 summary.append(dict(task_index=f['task_index'],episode_index=eid,plans=len(rr),first_score97=f['score97'],first_score_rank_ascending=1+sum(r['score97']<f['score97'] for r in rr[1:]),later_score97_mean=float(np.mean([r['score97'] for r in rr[1:]])),first_gain=f['gain'],first_gain_rank_descending=1+sum(r['gain']>f['gain'] for r in rr[1:]),later_gain_mean=float(np.mean([r['gain'] for r in rr[1:]])),first_rmse_improvement=f['rmse_improvement'],later_rmse_improvement_mean=float(np.mean([r['rmse_improvement'] for r in rr[1:]]))))
for name,data in [('PLANS.csv',rows),('EPISODES.csv',summary)]:
 with (ROOT/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
result=dict(states=len(rows),episodes=summary,first_is_lowest_score=sum(r['first_score_rank_ascending']==1 for r in summary),first_below_later_mean=sum(r['first_score97']<r['later_score97_mean'] for r in summary),first_is_largest_gain=sum(r['first_gain_rank_descending']==1 for r in summary),first_gain_above_later_mean=sum(r['first_gain']>r['later_gain_mean'] for r in summary),first_rmse_gain_above_later_mean=sum(r['first_rmse_improvement']>r['later_rmse_improvement_mean'] for r in summary))
(ROOT/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
for kind in ['similarity','action_error']:
 fig,axes=plt.subplots(4,3,figsize=(15,13))
 for ax,s in zip(axes.flat,summary):
  rr=sorted([r for r in rows if r['episode_index']==s['episode_index']],key=lambda r:r['plan']);x=[r['plan'] for r in rr]
  if kind=='similarity':
   ax.plot(x,[300-r['score97'] for r in rr],label='97 deficit');ax.plot(x,[300-r['score165'] for r in rr],label='165 deficit');ax.set_ylabel('300 - similarity score')
  else:
   ax.plot(x,[r['rmse97'] for r in rr],label='97');ax.plot(x,[r['rmse165'] for r in rr],label='165');ax.set_ylabel('First8 action RMSE vs Full')
  ax.axvline(1,color='gray',ls=':');ax.set_title(f"Task{s['task_index']} / episode{s['episode_index']}");ax.set_xlabel('Offline input index (frame0,8,16,...)');ax.grid(alpha=.2);ax.legend()
 fig.tight_layout();fig.savefig(ROOT/f'{kind}.png',dpi=160);plt.close(fig)
lines=['# 完整轨迹各推理位置的相似度与预算收益','','12条原标定数据集轨迹，共457输入点，每8帧取一次，从frame0开始；固定所有状态的初始噪声seed42。plan编号为离线输入序号，不是策略闭环产生的实际plan轨迹。','','Full300逐位置保存30×10×10 residual相似度；97/165固定原调度，对同状态同噪声计算动作误差。没有重新训练调度或策略。','',f"首次输入的97得分为全轨迹最低：{result['first_is_lowest_score']}/12；低于该轨迹后续均值：{result['first_below_later_mean']}/12。",f"首次输入的97→165相似度收益为全轨迹最大：{result['first_is_largest_gain']}/12；高于后续均值：{result['first_gain_above_later_mean']}/12。",f"首次输入的实际RMSE改善高于后续均值：{result['first_rmse_gain_above_later_mean']}/12。",'', '|任务|episode|输入点|首次97分数|得分从低到高排名|后续97均值|首次升级分数收益|收益从高到低排名|','|---|---:|---:|---:|---:|---:|---:|---:|']
for r in summary:lines.append(f"|{r['task_index']}|{r['episode_index']}|{r['plans']}|{r['first_score97']:.5f}|{r['first_score_rank_ascending']}|{r['later_score97_mean']:.5f}|{r['first_gain']:.5f}|{r['first_gain_rank_descending']}|")
lines+=['','![相似度损失曲线](similarity.png)','![真实动作误差曲线](action_error.png)','','这批轨迹不是已知首次升级救回的SR场景，不能据此给那些场景作机制归因。低相似度/较大动作误差不自动表示升预算改善任务成功率；多算的同状态收益与早期动作导致的长期轨迹改变需要区分。相似度来自完整计算，只用于离线诊断。未测速度或新的SR。']
(ROOT/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='episodes'}))
