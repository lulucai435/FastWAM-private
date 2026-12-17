"""Plot existing original fixed97 schedule scores; no new inference."""
from pathlib import Path
import csv,json,hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;source=R.parent/'PLANS.csv'
with source.open() as f:rows=list(csv.DictReader(f))
names=['adjust_bottle','beat_block_hammer','blocks_ranking_rgb','click_alarmclock','handover_block','hanging_mug','open_laptop','open_microwave','place_a2b_left','place_burger_fries','put_bottles_dustbin','stack_blocks_three']
fig,axs=plt.subplots(4,3,figsize=(16,13),sharey=True)
for i,ax in enumerate(axs.flat):
 rr=sorted([r for r in rows if int(r['task_index'])==i],key=lambda r:int(r['plan']))
 x=[int(r['plan']) for r in rr];y=[float(r['score97']) for r in rr]
 ax.plot(x,y,color='#2867a5',lw=1.8);ax.scatter(x[0],y[0],color='#d97706',zorder=3,label='First input')
 ax.set_title(f"Task {i}: {names[i]}\nepisode {rr[0]['episode_index']}, {len(rr)} inputs",fontsize=10)
 ax.set_xlabel('Offline input index');ax.set_ylabel('Fixed97 score');ax.grid(alpha=.22)
 ax.set_xlim(.5,max(x)+.5)
 if i==0:ax.legend(fontsize=8)
fig.suptitle('Original fixed97 schedule score along 12 dataset trajectories',fontsize=17,y=.99)
fig.text(.5,.012,'Same data as the raw-similarity curves: one dataset episode per task, 457 inputs; not closed-loop SR rollouts.\nScore = sum over 30 layers and 10 denoising steps of similarity to the latest refresh selected by the original97 mask. Maximum = 300.',ha='center',fontsize=10)
fig.tight_layout(rect=[0,.05,1,.965]);fig.savefig(R/'all_tasks_score97.png',dpi=180);fig.savefig(R/'all_tasks_score97.pdf');plt.close(fig)
(R/'PROVENANCE.json').write_text(json.dumps(dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),rows=len(rows),field='score97',schedule='original terminal_plain_b97 with step coverage; not the new no-coverage schedule',new_inference=False),indent=2)+'\n')
print(R/'all_tasks_score97.png')
