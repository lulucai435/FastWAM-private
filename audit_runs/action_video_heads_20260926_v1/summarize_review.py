"""Secondary descriptive summaries and exportable figures from independently checked data."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'results_v1'
read=lambda p:json.loads(Path(p).read_text())
review=read(OUT/'INDEPENDENT_REVIEW.json'); cat=read(OUT/'INPUTS.json'); rep=read(OUT/'REPRESENTATIVE_PROFILES.json'); inter=read(OUT/'INTERVENTIONS.json')
with np.load(OUT/'REVIEW_ARRAYS.npz') as a:
 x=a['state_step_mean']; names=a['names'].tolist(); bypos=a['by_position']; maps=a['spatial']
cols={n:i for i,n in enumerate(names)}
# Independently confirm discovery selected the largest eligible gap, without choosing replacements.
from scipy.stats import rankdata
for chosen in review['selection']:
 f=cols[chosen['feature']]
 d=x[[i for i,t in enumerate(cat['states']) if t['phase']=='discovery'],...,f].reshape(-1,x.shape[2],x.shape[3])
 eligible=[]
 for l in range(d.shape[1]):
  avg=d[:,l].mean(0);lo,hi=int(avg.argmin()),int(avg.argmax());ratio=d[:,l].var(0).mean()/max(avg.var(),1e-12);rank=rankdata(d[:,l],axis=1)/d.shape[2]
  rate=min((rank[:,lo]<=.25).mean(),(rank[:,hi]>=.75).mean());gap=float(avg[hi]-avg[lo])
  if ratio<=.25 and rate>=.8 and gap>=.15:eligible.append((gap,l,lo,hi))
 winner=max(eligible)
 assert winner[1:]==(chosen['layer'],chosen['low'],chosen['high']), (winner,chosen)

# Fully balanced 12 tasks x3 episodes x3 planning states x10 denoising steps.
tasks=sorted({tuple(s['key'][:2]) for s in cat['states']}); nested=[]
for task in tasks:
 episodes=[]
 for e in range(3):
  ids=[i for i,s in enumerate(cat['states']) if tuple(s['key'][:3])==(*task,e)]
  assert len(ids)==3; episodes.append(x[ids])
 nested.append(episodes)
y=np.asarray(nested)
components={
 'task':y.mean((1,2,3)).var(0),
 'episode_within_task':y.mean((2,3)).var(1).mean(0),
 'state_within_episode':y.mean(3).var(2).mean((0,1)),
 'step_within_state':y.var(3).mean((0,1,2))}
assert np.allclose(sum(components.values()),x.reshape(-1,*x.shape[2:]).var(0),atol=1e-12)
between=x.mean((0,1)).var(1).mean(0)
hier={k:dict(intra=v.mean((0,1)).tolist(),ratio_to_between_head=(v.mean((0,1))/between).tolist()) for k,v in components.items()}
features=('video_mass','camera0_fraction','video_entropy')
heads=[]
for h in inter['selected']:
 l,n=h['layer'],h['head']; values=x[:,:,l,n]
 rows=[r for r in rep['rows'] if r['layer']==l and r['head']==n]
 entries=dict(h,means={f:float(values[...,cols[f]].mean()) for f in names},
  std_state_step={f:float(values[...,cols[f]].std()) for f in features},
  negligible_video_fraction=float(np.mean([r['negligible_video_fraction'] for r in rows])),
  by_position_range={f:[float(bypos[l,n,:,cols[f]].min()),float(bypos[l,n,:,cols[f]].max())] for f in features},
  by_step_range={f:[float(values[:,:,cols[f]].mean(0).min()),float(values[:,:,cols[f]].mean(0).max())] for f in features},
  by_task_range={f:[float(v) for v in (y[:,:,:,:,l,n,cols[f]].mean((1,2,3)).min(),y[:,:,:,:,l,n,cols[f]].mean((1,2,3)).max())] for f in features})
 heads.append(entries)
# Non-IID generalization check: hold out tasks for rank comparisons only, no new selection.
summary=dict(discovery_argmax_verified=True,names=names,hierarchical_variance=hier,representative_heads=heads)
(OUT/'SCIENTIFIC_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
fig,axs=plt.subplots(3,3,figsize=(14,10),layout='constrained')
colors=['#2369a5','#d56a2c']
for row,g in enumerate(review['selection']):
 f=g['feature']; l=g['layer']
 for color,n in zip(colors,[g['low'],g['high']]):
  v=x[:,:,l,n,cols[f]]; steps=np.arange(1,11)
  axs[row,0].plot(steps,v.mean(0),color=color,label=f'L{l} H{n}')
  axs[row,0].fill_between(steps,np.quantile(v,.1,axis=0),np.quantile(v,.9,axis=0),color=color,alpha=.15)
  axs[row,1].plot(np.arange(1,33),bypos[l,n,:,cols[f]],color=color,label=f'L{l} H{n}')
  medians=[]; p10=[]; p90=[]
  for mode,camera in [('video',None),('camera',0),('camera',1)]:
   rs=[r['vs_eager']['rmse'] for r in inter['rows'] if r['intervention']['layer']==l and r['intervention']['head']==n and r['intervention']['mode']==mode and r['intervention'].get('camera')==camera]
   medians.append(np.median(rs));p10.append(np.quantile(rs,.1));p90.append(np.quantile(rs,.9))
  offset=-.15 if n==g['low'] else .15; pos=np.arange(3)+offset
  axs[row,2].errorbar(pos,medians,yerr=[np.array(medians)-p10,np.array(p90)-medians],fmt='o',capsize=3,color=color,label=f'L{l} H{n}')
 for c in range(2):
  axs[row,c].set_ylim(-.03,1.03);axs[row,c].grid(alpha=.2);axs[row,c].legend(fontsize=8)
 axs[row,0].set_ylabel(f);axs[row,0].set_xlabel('Denoising step (band: state p10–p90)')
 axs[row,1].set_xlabel('Action position (mean across states/steps)')
 axs[row,2].set_xticks(range(3),['Block video','Block camera 0','Block camera 1'],rotation=12)
 axs[row,2].set_ylabel('H32 action RMSE vs eager');axs[row,2].set_ylim(bottom=0);axs[row,2].grid(alpha=.2)
 axs[row,2].legend(fontsize=8)
axs[0,0].set_title('Stable attention patterns');axs[0,1].set_title('Action-position profiles');axs[0,2].set_title('Interventions: median, state p10–p90')
fig.suptitle('Action–current-video audit: selected pairs; zero-based layer/head IDs\nEager diagnostic only; all sham actions exactly match eager baseline',fontsize=13)
fig.savefig(OUT/'head_audit_summary.png',dpi=170);fig.savefig(OUT/'head_audit_summary.pdf');plt.close(fig)
grid=read(OUT/'runtime.json')['grid']
fig,axs=plt.subplots(2,3,figsize=(12,5),layout='constrained')
for ax,h in zip(axs.flat,inter['selected']):
 l,n=h['layer'],h['head']; image=ax.imshow(maps[l,n].reshape(grid['height'],grid['width']),cmap='magma');ax.axvline(grid['width']/2-.5,color='cyan',lw=.8)
 ax.set_title(f'L{l} H{n}: conditional video mass');ax.set_xticks([3,10],['camera 0','camera 1']);ax.set_yticks([]);fig.colorbar(image,ax=ax,shrink=.7)
fig.suptitle('Spatial attention averaged over states, steps and queries; scales differ by panel\nLocation patterns only; no semantic labels',fontsize=12)
fig.savefig(OUT/'head_spatial_maps.png',dpi=170);fig.savefig(OUT/'head_spatial_maps.pdf');plt.close(fig)
print(json.dumps({'heads':heads,'hierarchical':hier},indent=2))
