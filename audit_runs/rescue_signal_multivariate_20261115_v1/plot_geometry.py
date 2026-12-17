"""Plot frozen descriptive PCA; does not refit or select features/models."""
import os
os.environ['MPLCONFIGDIR']='/tmp/fastwam_multivariate_mpl'
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
r=json.loads((ROOT/'explore/EXPLORATION.json').read_text())
rows={x['state_id']:x for x in json.loads((ROOT/'DATASET.json').read_text())['rows']}
panels=[('routing_mi','Routing MI (42 states)'),('world_action_heads','World/action heads (42 states)'),
        ('history_video','Video history (32 states)'),('history_world_action','World/action history (32 states)')]
colors={1:'#17885d',0:'#86919d',-1:'#d34d4d'}
fig,axs=plt.subplots(2,2,figsize=(12.5,10))
for ax,(name,title) in zip(axs.flat,panels):
    g=r['families'][name]['geometry'];xy=np.asarray(g['coordinates']);ids=g['state_ids']
    for outcome in (0,-1,1):
        for first in (False,True):
            idx=[i for i,s in enumerate(ids) if rows[s]['delta_sr']==outcome and (rows[s]['index']==0)==first]
            if not idx:continue
            ax.scatter(xy[idx,0],xy[idx,1],s=65 if outcome else 36,marker='s' if first else 'o',
                       c=colors[outcome],alpha=.88 if outcome else .6,edgecolors='white',linewidths=.6,zorder=3 if outcome else 2)
    for i,s in enumerate(ids):
        row=rows[s]
        if row['delta_sr']==1 and row['index']>0:
            label='mug8 p6' if row['task']=='hanging_mug' else 'handover p1'
            ax.annotate(label,xy[i,:2],xytext=(6,8 if label.startswith('mug') else -14),textcoords='offset points',fontsize=9,
                        bbox=dict(boxstyle='round,pad=.15',fc='white',ec='none',alpha=.8),zorder=5)
    centers=np.asarray(g['clustering']['centers'])
    ax.scatter(centers[:,0],centers[:,1],marker='x',s=80,c='#273341',linewidths=1.4,zorder=4)
    for i,c in enumerate(centers):ax.annotate('C'+str(i),c[:2],xytext=(5,-12),textcoords='offset points',fontsize=9)
    ratios=g['pca']['explained_variance_ratio']
    ax.set_xlabel(f'PC1 ({100*ratios[0]:.1f}% variance)');ax.set_ylabel(f'PC2 ({100*ratios[1]:.1f}% variance)')
    ax.set_title(title,loc='left',fontsize=12,fontweight='bold');ax.grid(alpha=.15)
    ax.spines[['top','right']].set_visible(False)
legend=[Line2D([0],[0],marker='o',color='none',markerfacecolor=colors[v],markeredgecolor='white',markersize=8,label=label)
        for v,label in [(1,'Rescue'),(-1,'Harm'),(0,'No SR change')]]
legend += [Line2D([0],[0],marker='s',color='none',markerfacecolor='white',markeredgecolor='black',markersize=7,label='First plan'),
           Line2D([0],[0],marker='x',color='none',markeredgecolor='#273341',markersize=8,label='Cluster center')]
fig.legend(handles=legend,loc='upper center',ncol=5,frameon=False,bbox_to_anchor=(.5,.995))
fig.text(.5,.012,'Global, label-blind exploratory PCA. Clusters use 3 PCs; only 2 shown. Not held-out predictions.',ha='center',fontsize=10,color='#475260')
fig.tight_layout(rect=(0,.03,1,.95))
fig.savefig(ROOT/'results/GEOMETRY.png',dpi=170)
fig.savefig(ROOT/'results/GEOMETRY.svg')
print(ROOT/'results/GEOMETRY.png')
