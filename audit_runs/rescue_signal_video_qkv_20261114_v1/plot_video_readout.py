"""Illustrate the three fixed bands; no head/layer or threshold selection."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/fastwam-video-qkv-mpl')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT/'results/VIDEO_QKV_RESULTS.json').read_text())
states = {s['short_name']: s for s in data['states']}
bands = ['layers0_9', 'layers10_19', 'layers20_29']

def values(state, source='natural_history'):
    lookup = {r['band']:r['value'] for r in state['rows']
              if r['source']==source and r['family']=='joint_read_mismatch'}
    return [lookup[b] for b in bands]

fig, axes = plt.subplots(1,2,figsize=(11.5,4.5))
for name,color,label in [('hanging_mug/8/p6','#13795b','Mug8 p6: rescued'),
                         ('hanging_mug/9/p6','#64748b','Mug9 p6: unchanged')]:
    s=states[name]
    axes[0].plot(range(3),values(s),'-o',color=color,label=label)
    axes[0].plot(range(3),values(s,'controlled_history_diagnostic'),'--x',color=color,alpha=.7)
axes[0].set_title('Same task and plan index')
axes[0].legend(fontsize=9)
axes[0].text(.02,.02,'Solid: natural history\nDashed: old image + current context',
             transform=axes[0].transAxes,fontsize=8,color='#555555')
for label,color,title in [(0,'#94a3b8','Unchanged (24)'),(-1,'#bb3340','Harmed (6)'),(1,'#13795b','Rescued (2)')]:
    subset=[s for s in data['states'] if s['history_available'] and s['delta_sr']==label]
    for i,s in enumerate(subset):
        jitter=np.linspace(-.12,.12,len(subset))[i] if len(subset)>1 else 0
        axes[1].scatter(np.arange(3)+jitter,values(s),s=35 if label else 20,
                        color=color,alpha=.9 if label else .5,label=title if i==0 else None)
axes[1].set_title('All 32 history-valid states')
axes[1].legend(fontsize=9)
for ax in axes:
    ax.set_xticks(range(3),['Layers 0–9','Layers 10–19','Layers 20–29'])
    ax.set_ylabel('Joint read mismatch / current V RMS')
    ax.grid(axis='y',alpha=.22)
    ax.spines[['top','right']].set_visible(False)
fig.suptitle('Video Q/K/V capture changes; larger change is not necessarily useful computation',fontsize=11)
fig.tight_layout(rect=[0,.02,1,.92])
fig.savefig(ROOT/'results/VIDEO_READOUT.png',dpi=180)
fig.savefig(ROOT/'results/VIDEO_READOUT.svg')
