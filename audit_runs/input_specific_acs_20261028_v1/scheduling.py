"""Reuse the exact frozen pooled ACS solver and its per-layer quotas."""
import importlib.util
import sys
from trial import BASE,GLOBAL

for p in (BASE,GLOBAL):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
spec=importlib.util.spec_from_file_location('original_global_acs_prepare',GLOBAL/'prepare.py')
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
solve=original.solve

def score(sim,mask):
    import numpy as np
    from protocol import schedule_score
    m=np.asarray(mask,dtype=bool)
    return sum(schedule_score(sim[l],np.flatnonzero(~m[:,l]).tolist()) for l in range(30))
