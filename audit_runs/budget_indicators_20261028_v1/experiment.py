"""Frozen offline indicator comparison; no rollout or production policy changes."""
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'action_residual_acs_20261019_v1'
DYNAMIC=ROOT.parent/'global_dynamic_cache_20261025_v1'
PILOT=ROOT.parent/'control_feature_budget_20261027_v1'
DATA=Path('/data/code/FastWAM/data/robotwin_h64_assets/extracted_dataset/robotwin2.0')
BUDGETS=(0,25,40,50,60,65,70,75)
LANES=('world','sensitivity','action')

def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(str(p)+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def verify():
    for p,h in read(ROOT/'MANIFEST.json')['files'].items():assert sha(p)==h,p
def seal(folder,files,**meta):
    dump(folder/'COMPLETE.json',dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),files={f:sha(folder/f) for f in files},**meta))
def checked(folder):
    if not (folder/'COMPLETE.json').exists():return False
    r=read(folder/'COMPLETE.json');assert r['manifest_sha256']==sha(ROOT/'MANIFEST.json')
    for f,h in r['files'].items():assert sha(folder/f)==h,(folder,f)
    return r
def save_npz(p,**arrays):
    import numpy as np
    p=Path(p);tmp=Path(str(p)+f'.{os.getpid()}.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    tmp.replace(p)
def records(lane,group):
    p=ROOT/'jobs'/lane/group/'inputs';assert checked(p)
    return read(p/'INPUTS.json')
def state_dir(lane,group,index):return ROOT/'collected'/lane/group/f'{index:05d}'
def schedule_bank(scheme):
    import numpy as np
    source=read(DYNAMIC/'SCHEDULES.json')['budgets'];result=[]
    for b in BUDGETS:
        m=np.array(source[str(b)]['mask'],dtype=bool)
        if scheme=='early2':m[:2]=False
        elif scheme=='midpoint':
            m[:4]=np.array(source['50']['mask'])[:4]
            m[3,:3]=False;m[4,:3]=False
        else:assert scheme=='normal'
        assert not m[0].any()
        result.append(m)
    return np.stack(result)
