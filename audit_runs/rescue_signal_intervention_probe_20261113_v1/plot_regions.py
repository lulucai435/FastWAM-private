"""Explain the selected model-token interventions as a scientific figure."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parent

def main():
 states=json.loads((ROOT/'STATES.json').read_text())['rows']
 desired=('handover_block_0003_p0001','hanging_mug_0008_p0006','hanging_mug_0009_p0006','hanging_mug_0003_p0032')
 chosen=[next(s for s in states if s['state_id'].startswith(prefix)) for prefix in desired]
 fig,axs=plt.subplots(4,2,figsize=(8,17),constrained_layout=True)
 for row,s in enumerate(chosen):
  meta=json.loads((ROOT/'features'/s['state_id']/'METADATA.json').read_text())
  regions={r['name']:r for r in meta['region_details'] if r['valid']}
  with np.load(s['current']['path']) as f:im=f['input_image'][0].transpose(1,2,0).astype(float)
  im=(im+1)/2 if im.min()<0 else im
  for col,family in enumerate(['attention','novelty']):
   ax=axs[row,col];ax.imshow(np.clip(im,0,1))
   for name,color,style in [(family+f'_random{i}','cyan','--') for i in range(3)]+[('fixed_attention','magenta',':'),(family+'_target','yellow','-')]:
    if name not in regions:continue
    y0,x0,y1,x1=regions[name]['box']
    ax.add_patch(Rectangle((x0*32-.5,y0*32-.5),(x1-x0)*32,(y1-y0)*32,fill=False,color=color,linestyle=style,linewidth=2.0))
   ax.set_title(s['state_id'].rsplit('_',1)[0]+'\n'+family+' target',fontsize=9)
   ax.set_xticks([]);ax.set_yticks([])
 fig.suptitle('Yellow: selected region; cyan: matched random controls; magenta: fixed-position control',fontsize=10)
 out=ROOT/'results';out.mkdir(exist_ok=True);fig.savefig(out/'INTERVENTION_REGIONS.png',dpi=130);plt.close(fig)
 print('REGION_FIGURE_SAVED')

if __name__=='__main__':main()
