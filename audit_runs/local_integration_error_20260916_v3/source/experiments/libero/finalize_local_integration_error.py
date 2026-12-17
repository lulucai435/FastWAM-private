"""Merge raw state attempts, summarize, and make the five required plots."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from summarize_local_integration_error import summarize

def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 samples=[];conv=[]
 for path in sorted((a.raw/'states').glob('*/state.json')):
  x=json.loads(path.read_text());samples.extend(x['samples']);conv.append(x['state']|x['full_convergence']|{'field_invocations':x['field_invocations'],'logical_action_nfe':x['logical_action_nfe'],'estimator_extra_nfe':x['estimator_extra_nfe']})
 if len(conv)!=72 or len(samples)!=72*9*6:raise ValueError(f'Expected 72 states / 3888 samples, got {len(conv)} / {len(samples)}')
 def write(path,rows):
  with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 write(a.output/'audit_samples.csv',samples);write(a.output/'reference_convergence.csv',conv);summarize(a.output)
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 rows=list(csv.DictReader((a.output/'audit_samples.csv').open()));resolved=[r for r in rows if r['reference_resolved']=='True']
 plots=a.output/'plots';plots.mkdir(exist_ok=True)
 est=np.array([float(r['est_error']) for r in resolved]);true=np.array([float(r['true_error']) for r in resolved]);floor=1e-8
 fig,ax=plt.subplots();ax.scatter(np.maximum(est,floor),np.maximum(true,floor),s=4,alpha=.25);limits=[floor,max(est.max(),true.max())];ax.plot(limits,limits,'k--');ax.set(xscale='log',yscale='log',xlabel='estimated WRMS',ylabel='true WRMS');fig.tight_layout();fig.savefig(plots/'estimated_vs_true_loglog.png',dpi=170);plt.close(fig)
 by=list(csv.DictReader((a.output/'audit_by_rho.csv').open()));labels=[r['rho'] for r in by]
 for field,name,ylabel in [('far_resolved','far_by_rho.png','FAR'),('under_ratio_p95','underestimation_by_rho.png','P95 underestimation')]:
  fig,ax=plt.subplots();ax.plot(labels,[float(r[field]) if r[field] else np.nan for r in by],'o-');ax.set(xlabel='rho',ylabel=ylabel);fig.tight_layout();fig.savefig(plots/name,dpi=170);plt.close(fig)
 sigma=list(csv.DictReader((a.output/'audit_by_sigma.csv').open()));regions=sorted({r['sigma_region'] for r in sigma});
 fig,ax=plt.subplots()
 for rho in labels:ax.plot(regions,[float(next(r['far_resolved'] for r in sigma if r['rho']==rho and r['sigma_region']==s) or np.nan) for s in regions],'o-',label=rho)
 ax.legend();ax.set(xlabel='sigma region',ylabel='FAR');ax.tick_params(axis='x',rotation=25);fig.tight_layout();fig.savefig(plots/'far_by_sigma.png',dpi=170);plt.close(fig)
 jump=[r for r in resolved if r['rho']=='jump-to-end'];fig,ax=plt.subplots();ax.scatter([float(r['est_error']) for r in jump],[float(r['true_error']) for r in jump],s=5,alpha=.3);ax.set(xlabel='jump estimated',ylabel='jump true');fig.tight_layout();fig.savefig(plots/'jump_estimated_vs_true.png',dpi=170);plt.close(fig)
 print(json.dumps({'states':len(conv),'samples':len(samples),'resolved':len(resolved)},indent=2))
if __name__=='__main__':main()
