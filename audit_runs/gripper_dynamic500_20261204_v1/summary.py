"""Summarize actual dose, paired success, and latency; each scene counts once."""
from pathlib import Path
import fcntl
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'routes'))
from common import outdir, read, write, sha

def summarize_task(task,arm):
    controls=read(ROOT/'BASELINES.json')[task]
    rows=[]
    for i,base in enumerate(controls):
        p=outdir(arm,task)/'episodes'/f'{i:04d}.json'
        ep=read(p)
        assert ep['pair_sha256']==base['pair_sha256'] and ep['arm']==arm
        high=sum(x['budget']==150 for x in ep['plans'])
        assert ep['total_layer_calls']==ep['replans']*68+82*high
        row=dict(scene=i,success=ep['success'],fixed68=base['success'],high=high,plans=ep['replans'],
                 calls=ep['total_layer_calls'],ms=ep['total_selection_and_model_ms'],wall_s=ep['rollout_wall_s'],
                 eager_fallback=int(ep['numerical_fallback']))
        if arm=='random':
            ref=ep['random_reference']
            assert ref['sha256']==sha(ref['path'])
            row.update(edge_success=read(ref['path'])['success'], dose_shortfall=ref['high_count']-high)
            assert row['dose_shortfall']>=0
        rows.append(row)
    dest=ROOT/'summary'/arm/f'{task}.json'
    write(dest,rows)
    with (ROOT/'summary/update.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        results={}
        for name in ('edge','anticipate','random'):
            all_rows=[r for p in sorted((ROOT/'summary'/name).glob('*.json')) for r in read(p)]
            if not all_rows: continue
            totals={key:sum(r[key] for r in all_rows) for key in ('success','fixed68','high','plans','calls','ms','wall_s','eager_fallback')}
            totals.update(scored=len(all_rows), target=500,
                          gained=sum(r['success'] and not r['fixed68'] for r in all_rows),
                          lost=sum(r['fixed68'] and not r['success'] for r in all_rows))
            if name=='random':
                totals.update(dose_shortfall=sum(r['dose_shortfall'] for r in all_rows),
                              dose_exact_scenes=sum(r['dose_shortfall']==0 for r in all_rows),
                              gained_vs_edge=sum(r['success'] and not r['edge_success'] for r in all_rows),
                              lost_vs_edge=sum(r['edge_success'] and not r['success'] for r in all_rows))
            totals.update(high_rate=totals['high']/totals['plans'],mean_budget=totals['calls']/totals['plans'],
                          ms_per_plan=totals['ms']/totals['plans'])
            results[name]=totals
        write(ROOT/'RESULTS.json',results)
