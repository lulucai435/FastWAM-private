"""Immutable input-specific versus pooled ACS experiment bookkeeping."""
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent
AUDIT=ROOT.parent
BASE=AUDIT/'action_residual_acs_20261019_v1'
GLOBAL=AUDIT/'global_dynamic_cache_20261025_v1'
INDICATORS=AUDIT/'budget_indicators_20261028_v1'
BUDGETS=(50,60,75)
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(str(p)+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def verify():
    m=read(ROOT/'MANIFEST.json')
    for p,h in m['files'].items():assert sha(p)==h,p
    print('MANIFEST_VERIFIED',len(m['files']),flush=True)
def seal(folder,names,**meta):
    dump(folder/'COMPLETE.json',dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),files={n:sha(folder/n) for n in names},**meta))
def checked(folder):
    p=folder/'COMPLETE.json'
    if not p.exists():return False
    r=read(p);assert r['manifest_sha256']==sha(ROOT/'MANIFEST.json')
    for n,h in r['files'].items():assert sha(folder/n)==h,(folder,n)
    return r
def save_npz(p,**arrays):
    import numpy as np
    tmp=Path(str(p)+f'.{os.getpid()}.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    tmp.replace(p)
def rmse8(actions,reference):
    import numpy as np
    assert actions.shape[-2:]==reference.shape[-2:]==(32,14)
    return np.sqrt(np.mean((actions[...,:8,:]-reference[...,:8,:])**2,axis=(-2,-1)))
