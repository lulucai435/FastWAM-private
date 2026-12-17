"""Remove only the step2 first-three-layer constraint; keep exact97 and terminal anchor."""
import json,hashlib,importlib.util,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
AUD=ROOT.parent
OLD=AUD/'corrected_budget_frontier_20261108_v1'
def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d): p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def load(name,p):
 spec=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
assert not (ROOT/'MANIFEST.json').exists()
solver=load('prefix_solver',AUD/'acs_allocation_20261101_v1/schedule_solver.py')
cliff=load('prefix_calibration',AUD/'cache_cliff_20261029_v1/schedules.py')
sim,_,cal=cliff.load_calibration()
result=solver.solve_schedule(sim,97,layer_counts=None,step_weights=None,prefix_layers=0,require_step_coverage=True,terminal_anchor=True,require_optimal=True)
bank=read(OLD/'SCHEDULES.json'); original=next(r for r in bank['arms'] if r['name']=='terminal_plain_b97')
mask=np.asarray(result['mask'],dtype=bool); oldmask=np.asarray(original['mask'],dtype=bool)
new=dict(name='terminal97_no_prefix',calls=97,mask=mask.tolist(),family='terminal_plain_no_prefix',source={'calibration':cal,'solver':str(AUD/'acs_allocation_20261101_v1/schedule_solver.py')},solver=result,calls_per_step=(~mask).sum(1).tolist(),updates_per_layer=(~mask).sum(0).tolist(),mask_sha256=hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest())
assert (~mask).sum()==97 and not mask[0].any() and not mask[-1].any() and not mask.all(1).any()
write(ROOT/'MASK_COMPARISON.json',dict(identical=bool(np.array_equal(mask,oldmask)),changed_positions=[dict(step=int(t)+1,layer=int(l)+1,old_fresh=bool(not oldmask[t,l]),new_fresh=bool(not mask[t,l])) for t,l in np.argwhere(mask!=oldmask)],old_score=solver.mask_score(sim,oldmask),new_score=solver.mask_score(sim,mask),calls_per_step=new['calls_per_step'],updates_per_layer=new['updates_per_layer']))
arms=[next(r for r in bank['arms'] if r['name']==n) for n in ['full','global50']]+[original]
if not np.array_equal(mask,oldmask): arms.append(new)
write(ROOT/'SCHEDULES.json',dict(arms=arms))
write(ROOT/'COHORT.json',read(OLD/'COHORT.json'))
protocol=read(OLD/'PROTOCOL.json');protocol.update(objective='Ablate step2 first3 refresh only, fixed97 exact budget; same calibration, terminal anchor and step coverage',budgets=[300,165,97],bank='Full,global50,original terminal97,no-prefix terminal97',candidate_order=[r['name'] for r in arms[2:]],checks=['Exact fresh counts','First and last step fresh; every step covered','Same-mask compiled/graph identity','No timed compilation'],resource=dict(gpus=1,workers=1,arms_per_batch=2,platform='Local H10080GB'),prefix_layers=0)
write(ROOT/'PROTOCOL.json',protocol)
code=(OLD/'run_experiment.py').read_text();old="assert not mask[0].any() and not mask[1, :3].any() and not mask.all(axis=1).any()";assert code.count(old)==1
code=code.replace(old,"assert not mask[0].any() and not mask.all(axis=1).any()\n        if arm['calls'] == 97:\n            assert not mask[-1].any()")
(ROOT/'run_experiment.py').write_text(code)
env=(AUD/'initial_world_classifier_20261120_v1/runtime_env.sh').read_text().replace(str(AUD/'initial_world_classifier_20261120_v1'),str(ROOT))
(ROOT/'runtime_env.sh').write_text(env)
files={str(p):sha(p) for p in ROOT.iterdir() if p.is_file()}
files.update(cal['files'])
for p in [OLD/'run_experiment.py',OLD/'SCHEDULES.json',AUD/'acs_allocation_20261101_v1/schedule_solver.py']:
 files[str(p)]=sha(p)
write(ROOT/'MANIFEST.json',dict(files=files,description='Only prefix_layers changes3 to0; rerun all quality and timing anchors on same allocation',sr_measured=False))
print((ROOT/'MASK_COMPARISON.json').read_text())
