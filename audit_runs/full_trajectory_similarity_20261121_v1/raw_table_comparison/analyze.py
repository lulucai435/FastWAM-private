import json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
by={}
mask=np.triu(np.ones((10,10),dtype=bool),1)
for p in sorted((ROOT/'states').glob('*/COMPLETE.json')):
 d=json.loads((p.parent/'METRICS.json').read_text())['state']
 s=np.load(p.parent/'DATA.npz')['cosine'].astype(float)
 assert s.shape==(30,10,10)
 by.setdefault(d['episode_index'],[]).append((d['plan_index'],s,d['task_index']))
rows=[];first=[];second=[]
for eid,rr in sorted(by.items()):
 rr.sort(key=lambda x:x[0]);a,b=rr[0][1],rr[1][1];first.append(a);second.append(b)
 aa=a[:,mask];bb=b[:,mask]
 rows.append(dict(task=rr[0][2],episode=eid,first_mean=float(aa.mean()),second_mean=float(bb.mean()),delta=float((bb-aa).mean()),layers_higher=int((bb.mean(1)>aa.mean(1)).sum()),pair_fraction_higher=float((bb>aa).mean()),first_adjacent=float(np.diagonal(a,offset=1,axis1=1,axis2=2).mean()),second_adjacent=float(np.diagonal(b,offset=1,axis1=1,axis2=2).mean()),later_mean=float(np.mean([x[1][:,mask].mean() for x in rr[1:]]))))
a=np.array(first);b=np.array(second)
summary=dict(episodes=len(rows),second_higher=sum(r['delta']>0 for r in rows),first_mean=float(a[:,:,mask].mean()),second_mean=float(b[:,:,mask].mean()),second_adjacent_higher=sum(r['second_adjacent']>r['first_adjacent'] for r in rows),first_adjacent_mean=float(np.diagonal(a,offset=1,axis1=2,axis2=3).mean()),second_adjacent_mean=float(np.diagonal(b,offset=1,axis1=2,axis2=3).mean()),first_below_later_mean=sum(r['first_mean']<r['later_mean'] for r in rows),overall_pair_fraction_higher=float((b[:,:,mask]>a[:,:,mask]).mean()),layers_higher_after_episode_average=int((b[:,:,mask].mean((0,2))>a[:,:,mask].mean((0,2))).sum()))
(OUT/'RESULTS.json').write_text(json.dumps(dict(summary=summary,episodes=rows),indent=2)+'\n')
with (OUT/'EPISODES.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
fig,axs=plt.subplots(1,3,figsize=(13,4))
m1=a.mean((0,1));m2=b.mean((0,1));delta=m2-m1
for ax,mat,title in zip(axs,[m1,m2,delta],['First input: mean cosine','Second input: mean cosine','Second minus first']):
 if ax is axs[2]: im=ax.imshow(mat,cmap='RdBu_r',vmin=-abs(delta).max(),vmax=abs(delta).max())
 else: im=ax.imshow(mat,cmap='viridis',vmin=min(m1.min(),m2.min()),vmax=1)
 ax.set_title(title);ax.set_xlabel('Denoising step');ax.set_ylabel('Denoising step');ax.set_xticks(range(10),range(1,11));ax.set_yticks(range(10),range(1,11));fig.colorbar(im,ax=ax)
fig.tight_layout();fig.savefig(OUT/'first_second_tables.png',dpi=160);plt.close(fig)
lines=['# 首次与第二次输入：原始残差相似度表对比','','直接比较原始30×10×10余弦相似度，不使用97/165调度得分。排除恒为1的对角线，每层使用45个不重复去噪步对；30层及12条轨迹等权。相邻步单独统计。输入是原数据集frame0与frame8，不是闭环运行轨迹。固定初始噪声seed42。','',json.dumps(summary,ensure_ascii=False,indent=2),'','|任务|episode|第一次平均|第二次平均|差值|升高层数/30|升高格子比例|','|---|---|---|---|---|---|---|']
for r in rows: lines.append(f"|{r['task']}|{r['episode']}|{r['first_mean']:.6f}|{r['second_mean']:.6f}|{r['delta']:+.6f}|{r['layers_higher']}|{r['pair_fraction_higher']:.1%}|")
lines+=['','![原始表对比](first_second_tables.png)']
(OUT/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(summary,indent=2));print(json.dumps(rows,indent=2))
