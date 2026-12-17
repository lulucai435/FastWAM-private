import os,json
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/fastwam_onset_plot')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
sel=json.loads((ROOT/'SELECTION.json').read_text());rows=json.loads(Path(sel['source_curves']).read_text())
fig,axes=plt.subplots(2,2,figsize=(13,8),sharey=True)
for ax,s in zip(axes.flat,sel['selections']):
 r=sorted([r for r in rows if r['scene']==s['scene']],key=lambda r:r['plan'])
 ax.plot([r['plan'] for r in r],[r['mean_cosine'] for r in r],lw=1.3)
 ax.axvspan(s['onset_plan1']-.5,s['valley_plan1']+.5,color='orange',alpha=.25,label='Onset through valley')
 ax.axvspan(s['stable_start_plan1']-.5,s['stable_end_plan1']+.5,color='green',alpha=.18,label='Stable: same count')
 ax.axvline(s['onset_plan1'],color='orange',ls='--',label=f"Onset plan {s['onset_plan1']}")
 ax.axvline(s['valley_plan1'],color='red',ls=':',label=f"Prior valley {s['valley_plan1']}")
 ax.set_title(f"Hanging mug scene {s['scene']} | matched duration {s['duration']}");ax.set_xlabel('Baseline fixed97 plan index');ax.set_ylabel('Mean residual cosine');ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('Offline onset windows fixed before new outcomes');fig.tight_layout();fig.savefig(ROOT/'onset_windows.png',dpi=170);fig.savefig(ROOT/'onset_windows.pdf')
