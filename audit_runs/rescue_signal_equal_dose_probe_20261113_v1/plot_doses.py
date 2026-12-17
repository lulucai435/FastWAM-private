"""Fixed diagnostic dose-response plot, no fitted predictor."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent

def main():
 d=json.loads((ROOT/'results/EQUAL_DOSE_RESULTS.json').read_text())
 choices=[('hanging_mug',8,6,'mug8 p6: rescued','#168039','-'),
          ('hanging_mug',9,6,'mug9 p6: unchanged','#777777','-'),
          ('hanging_mug',3,32,'mug3 p32: harmed','#8b1a1a','--'),
          ('handover_block',3,1,'handover p1: rescued','#168039','--'),
          ('hanging_mug',0,10,'mug0 p10: harmed','#df4545','-'),
          ('hanging_mug',3,10,'mug3 p10: harmed','#b95e00','-')]
 fig,ax=plt.subplots(figsize=(7,4.5),constrained_layout=True)
 for task,scene,index,label,color,style in choices:
  rows=sorted([r for r in d['comparisons'] if r['target_family']=='novelty' and r['task']==task and r['scene']==scene and r['index']==index],key=lambda r:r['dose_fraction'])
  ax.plot([r['dose_fraction'] for r in rows],[r['primary_contrast']['lost_delta_component'] if r['primary_match_valid'] else float('nan') for r in rows],label=label,color=color,linestyle=style,marker='o')
 ax.axhline(0,color='black',linewidth=.7);ax.set_xticks([.5,1.]);ax.set_xlim(.45,1.05)
 ax.set_xlabel('Matched dose fraction (within each state and budget layer)')
 ax.set_ylabel('Signed component loss: target minus random')
 ax.set_title('Novelty regions: direction and ranking depend on dose')
 ax.legend(fontsize=8,loc='best');fig.savefig(ROOT/'results/DOSE_RESPONSE.png',dpi=160);plt.close(fig)
 print('DOSE_RESPONSE_FIGURE_SAVED')

if __name__=='__main__':main()
