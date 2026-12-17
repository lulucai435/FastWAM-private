"""Static cost/error evidence; oracle is explicitly retrospective."""
import csv
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/fastwam-mpl-evidence')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
r=json.loads((ROOT/'EVIDENCE_NUMBERS.json').read_text())
a=np.load(ROOT/'evidence_arrays.npz');e=a['errors'];c=a['calls'];budgets=r['budgets']
series=[]
for b,cost,error in zip(budgets,c,e.mean(0)):
    series.append(dict(series='fixed_schedule',budget=b,calls=float(cost),mean_rmse=float(error)))
for cost in (165,192,232,300):
    mix=(300-cost)/135*e[:,3].mean()
    oracle=r['frontiers'][str(cost)]['oracle'] if cost!=300 else {'mean_calls':300.,'mean_rmse8':0.}
    series += [dict(series='random_full_g50_expected',budget='',calls=cost,mean_rmse=float(mix)),
               dict(series='retrospective_oracle',budget='',calls=oracle['mean_calls'],mean_rmse=oracle['mean_rmse8'])]
with (ROOT/'cost_error_frontier.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=['series','budget','calls','mean_rmse']);w.writeheader();w.writerows(series)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
for ax in axes:
    ax.plot(c,e.mean(0),'.--',color='0.5',label='Fixed ACS schedule')
    for b,cost,error in zip(budgets,c,e.mean(0)):
        if ax is axes[0] or cost>=165:ax.annotate('Full' if b==0 else f'G{b}',(cost,error),xytext=(3,5),textcoords='offset points',fontsize=8)
    for key,label,color in [('random_full_g50_expected','Random Full / G50 (expectation)','#D98128'),
                            ('retrospective_oracle','Oracle: retrospective true errors','#2474A6')]:
        rows=[s for s in series if s['series']==key]
        ax.plot([s['calls'] for s in rows],[s['mean_rmse'] for s in rows],'o-',color=color,label=label,ms=4)
    ax.set_xlabel('Mean recomputed layer calls per planning input')
    ax.set_ylabel('Mean action RMSE vs same-input Full')
    ax.grid(alpha=.15)
axes[0].set(title='All measured fixed budgets',xlim=(90,310),ylim=(-.002,.064))
axes[1].set(title='Budget mixing vs input-aware allocation',xlim=(158,307),ylim=(-.00015,.0035))
axes[1].legend(fontsize=8,loc='upper right')
fig.suptitle('142 reused exploratory states / 12 tasks | Layer calls exclude selector overhead',fontsize=12)
fig.supxlabel('Oracle points are offline diagnostics; connecting lines do not measure intermediate budgets.',fontsize=9)
fig.savefig(ROOT/'cost_error_frontier.png',dpi=180)
fig.savefig(ROOT/'cost_error_frontier.pdf')
