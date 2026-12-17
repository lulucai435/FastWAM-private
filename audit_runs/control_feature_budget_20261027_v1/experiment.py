"""Immutable, diagnostic-only control-feature pilot; no formal rollout mutation."""
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'action_residual_acs_20261019_v1'
DYNAMIC=ROOT.parent/'global_dynamic_cache_20261025_v1'
PRIOR=ROOT.parent/'dynamic_cache_budget_20261025_v1'
VIDEO=ROOT.parent/'video_refresh_20261021_v1'
DATA=Path('/data/code/FastWAM/data/robotwin_h64_assets/extracted_dataset/robotwin2.0')
BUDGETS=(0,25,50,75)
PREFIX_LAYERS=(2,14,29)
PATCH_SITE=(5,14)
SITES=('prefix_l2','prefix_l14','prefix_l29','patch_s5_l14')
FAMILIES=('probe19','pca','sae','bsf')

def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def verify():
    for p,h in read(ROOT/'MANIFEST.json')['files'].items():assert sha(p)==h,p
def seal(folder,files,**meta):
    dump(folder/'COMPLETE.json',dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),
        files={f:sha(folder/f) for f in files},**meta))
def checked(folder):
    if not (folder/'COMPLETE.json').exists():return False
    r=read(folder/'COMPLETE.json');assert r['manifest_sha256']==sha(ROOT/'MANIFEST.json')
    for f,h in r['files'].items():assert sha(folder/f)==h,(folder,f)
    return r
def state_dir(group,index):return ROOT/'collected'/group/f'{index:05d}'
def save_npz(path,**arrays):
    import numpy as np
    tmp=Path(str(path)+f'.{os.getpid()}.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    tmp.replace(path)
def records(group):
    p=ROOT/'jobs'/group/'inputs'
    assert checked(p),p
    return read(p/'INPUTS.json')
