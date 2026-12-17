"""Label-free pooled-attention and collage-seam controls for the new spatial readout."""
import numpy as np
from rescue_common import ROOT,read,write

def score(a,n,v,view,keep):
 m=(view==v)&keep
 if not m.any() or a[m].sum()==0:return 0.
 return float(np.sum(a[m]*n[m])/a[m].sum()-n[m].mean())

def main():
 states=read(ROOT/'STATES.json')['rows'];labels={x['state_id']:x for x in read(ROOT/'LABELS.json')['rows']};fs=[]
 for s in states:
  with np.load(ROOT/'features'/s['state_id']/'FEATURES.npz') as f:fs.append({k:f[k].copy() for k in f})
 att=np.stack([f['attention_mean_map'].reshape(-1) for f in fs]);rows=[]
 for i,(s,f) in enumerate(zip(states,fs)):
  a=att[i];fixed=np.delete(att,i,axis=0).mean(0)
  novelty=f['novelty_map'].reshape(-1);view=f['view_id_map'].reshape(-1);valid=f['valid_map'].reshape(-1).astype(bool);boundary=f['boundary_map'].reshape(-1).astype(bool)
  r=dict(state_id=s['state_id'],delta_sr=labels[s['state_id']]['delta_sr'],attention_vs_other_states_cos=float(a@fixed/(np.linalg.norm(a)*np.linalg.norm(fixed))))
  for j,name in enumerate(['head','left','right']):
   mask=(view==j)&valid
   r[name+'_novelty_mean']=float(novelty[mask].mean())
   r[name+'_current']=score(a,novelty,j,view,valid)
   r[name+'_fixed_attention']=score(fixed,novelty,j,view,valid)
   r[name+'_without_seam']=score(a,novelty,j,view,valid&~boundary)
  rows.append(r)
 write(ROOT/'results/SPATIAL_FOLLOWUP.json',dict(rows=rows,interpretation='No labels used to construct pooled attention or seam controls; small outcome-selected development set'))
 for r in rows:print(r['state_id'].rsplit('_',1)[0],r['delta_sr'],*[round(r['right_'+k],7) for k in ['current','fixed_attention','without_seam','novelty_mean']],round(r['attention_vs_other_states_cos'],4))

if __name__=='__main__':main()
