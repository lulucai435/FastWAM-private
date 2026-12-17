import json
from pathlib import Path
import numpy as np
from protocol import sha, read, dump, csv_write, states

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent/'action_residual_acs_20261019_v1'
OLD = BASE/'attempts/recovery_20261020_32722aac-a8ab-40cf-9874-f95bee8e6f4c'


def verify():
    manifest = read(ROOT/'manifest.json')
    for n,h in manifest['files'].items():
        assert sha(ROOT/n)==h, n
    for n,h in manifest['base_files'].items():
        assert sha(BASE/n)==h, n
    from protocol import verify_code, load_schedule
    verify_code()
    path = OLD/'schedules/global_50.json'
    assert sha(path)==manifest['whole50_schedule_sha256']
    load_schedule(path)


def finish(out, files, **metadata):
    dump(out/'COMPLETE.json',dict(manifest_sha256=sha(ROOT/'manifest.json'),
        files={n:sha(out/n) for n in files},**metadata))


def checked(out):
    d=read(out/'COMPLETE.json')
    assert d['manifest_sha256']==sha(ROOT/'manifest.json')
    for n,h in d['files'].items(): assert sha(out/n)==h,n
    return d


def summary(rows):
    v=np.array([r['rmse'] for r in rows])
    return dict(mean_rmse=float(v.mean()),p90_rmse=float(np.quantile(v,.9)),
                max_rmse=float(v.max()),max_abs=max(r['max_abs'] for r in rows))


def whole_mask():
    from protocol import load_schedule
    return load_schedule(OLD/'schedules/global_50.json')[0]


def make_loop(model, method, plans, compiled=False):
    from runtime import ActionLoop
    from bac_runtime import BACLoop
    if method=='full': return ActionLoop(model,compiled=compiled)
    if method=='whole50': return ActionLoop(model,mask=whole_mask(),compiled=compiled)
    return BACLoop(model,mask=plans[method]['mask'],compiled=compiled)
