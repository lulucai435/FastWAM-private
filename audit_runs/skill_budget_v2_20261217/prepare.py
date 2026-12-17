import sys
from common import *
import numpy as np
sys.path.insert(0,str(ROOT.parent/'acs_allocation_20261101_v1'))
from schedule_solver import solve_schedule
old=ROOT.parent/'handover_dose1000_20261216_v1'
table=ROOT.parent/'task_terminal97_all50_20261125_v1/calibration/tables/shared50.npy'
assert sha(table)=='644c9cc73ff59d0840522552d702d4eac0fffe2938d296f96ec905cc144635a6'
rows=read(old/'SCHEDULES.json')
for b in (150,200,250):
    r=solve_schedule(np.load(table),b,prefix_layers=0,terminal_anchor=True,require_step_coverage=True,time_limit_seconds=300)
    r.update(calls=b,mask_sha256=hashlib.sha256(json.dumps(r['mask'],separators=(',',':')).encode()).hexdigest())
    if b==150: assert r['mask']==rows['150']['mask']
    else: rows[str(b)]=r
    print(b,r['calls_per_step'],flush=True)
write(BANK_FILE,{str(b):rows[str(b)] for b in sorted(set(BUDGET.values()))})
for t in START:
    config=read(old/'handover_mic.json')
    config.update(task_name=t)
    write(ROOT/(t+'.json'),config)
    bank(t,'fixed68')
