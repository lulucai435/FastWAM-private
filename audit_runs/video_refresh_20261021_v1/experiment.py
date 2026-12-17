import json
from pathlib import Path
import numpy as np
from protocol import read,dump,sha,states,csv_write,load_schedule,verify_code

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'action_residual_acs_20261019_v1'
WHOLE=BASE/'attempts/recovery_20261020_32722aac-a8ab-40cf-9874-f95bee8e6f4c/schedules/global_50.json'


def verify(data=False):
    m=read(ROOT/'manifest.json')
    for n,h in m['files'].items():assert sha(ROOT/n)==h,n
    for n,h in m['base_files'].items():assert sha(BASE/n)==h,n
    assert sha(WHOLE)==m['whole_schedule_sha256']
    verify_code();load_schedule(WHOLE)
    if data:
        for n,h in read(ROOT/'sequences.json')['source_files'].items():assert sha(n)==h,n


def seal(path,files,**meta):
    dump(path/'COMPLETE.json',dict(manifest_sha256=sha(ROOT/'manifest.json'),
        files={n:sha(path/n) for n in files},**meta))


def checked(path):
    r=read(path/'COMPLETE.json');assert r['manifest_sha256']==sha(ROOT/'manifest.json')
    for n,h in r['files'].items():assert sha(path/n)==h,n
    return r


def summary(rows):
    result={}
    for key in ('rmse8','rmse32','max_abs','wall_ms'):
        a=np.array([x[key] for x in rows],dtype=float)
        result[key]=dict(mean=float(a.mean()),median=float(np.median(a)),p90=float(np.quantile(a,.9)))
    return result


def errors(action,reference):
    d=action.float()-reference.float()
    assert tuple(d.shape)==(32,14) and bool(__import__('torch').isfinite(d).all())
    return dict(rmse8=float(d[:8].square().mean().sqrt()),rmse32=float(d.square().mean().sqrt()),max_abs=float(d.abs().max()))


def global_loop(model):
    from runtime import ActionLoop,GraphLoop
    return GraphLoop(ActionLoop(model,mask=load_schedule(WHOLE)[0],compiled=True))
