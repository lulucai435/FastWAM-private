"""Immutable experiment configuration and atomic per-phase checkpoints."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'action_residual_acs_20261019_v1'
VIDEO=ROOT.parent/'video_refresh_20261021_v1'
PRIOR=ROOT.parent/'dynamic_cache_budget_20261025_v1'
CAL=BASE/'attempts/recovery_20261020_32722aac-a8ab-40cf-9874-f95bee8e6f4c'
DATA=Path('/data/code/FastWAM/data/robotwin_h64_assets/extracted_dataset/robotwin2.0')
BUDGETS=(0,25,40,50,60,65,70,75)
TOLERANCES=(.003,.005,.01)


def read(p):return json.loads(Path(p).read_text())


def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temp.replace(p)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def verify():
    m=read(ROOT/'MANIFEST.json')
    for p,h in m['files'].items():assert sha(p)==h,p


def seal(folder,files,**meta):
    dump(folder/'COMPLETE.json',dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),
         files={f:sha(folder/f) for f in files},**meta))


def checked(folder):
    if not (folder/'COMPLETE.json').exists():return False
    x=read(folder/'COMPLETE.json');assert x['manifest_sha256']==sha(ROOT/'MANIFEST.json')
    for f,h in x['files'].items():assert sha(folder/f)==h,(folder,f)
    return x
