"""CPU-only: remove step coverage; keep original similarity, budget and anchors."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent;AUD=ROOT.parent
sys.path.insert(0,str(AUD/'acs_allocation_20261101_v1'))
from schedule_solver import solve_schedule,mask_score
source=AUD/'global_dynamic_cache_20261025_v1/similarity.npy'
bank=AUD/'corrected_budget_frontier_20261108_v1/SCHEDULES.json'
sim=np.load(source);old=np.array(next(a['mask'] for a in json.loads(bank.read_text())['arms'] if a['name']=='terminal_plain_b97'),bool)
assert sim.shape==(30,10,10) and (~old).sum()==97
results={}
for coverage in (True,False):
 result=solve_schedule(sim,97,prefix_layers=3,require_step_coverage=coverage,terminal_anchor=True,time_limit_seconds=120)
 results['coverage' if coverage else 'no_coverage']=result
 print(coverage,result['calls_per_step'],result['weighted_score'],result['optimal_within_solver_tolerances'],flush=True)
a=np.array(results['coverage']['mask'],bool);b=np.array(results['no_coverage']['mask'],bool)
assert abs(mask_score(sim,old)-results['coverage']['weighted_score'])<1e-8
assert results['no_coverage']['weighted_score']>=results['coverage']['weighted_score']-1e-8
assert (~b).sum()==97 and not b[0].any() and not b[9].any() and not b[1,:3].any()
changes=[]
for t,l in np.argwhere(old!=b):changes.append(dict(step=int(t+1),layer=int(l+1),was_fresh=bool(not old[t,l]),now_fresh=bool(not b[t,l])))
meta=dict(old_calls_per_step=(~old).sum(1).tolist(),old_score=mask_score(sim,old),resolved_covered_matches_old_mask=bool(np.array_equal(old,a)),score_improvement=results['no_coverage']['weighted_score']-results['coverage']['weighted_score'],changes=changes,zero_refresh_steps=(np.flatnonzero(b.all(1))+1).tolist(),sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,bank,AUD/'acs_allocation_20261101_v1/schedule_solver.py',Path(__file__)]},new_rollouts=0)
(ROOT/'RESULTS.json').write_text(json.dumps(dict(metadata=meta,solves=results),ensure_ascii=False,indent=2)+'\n')
print(json.dumps(meta,ensure_ascii=False),flush=True)
