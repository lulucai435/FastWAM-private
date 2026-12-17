"""Import validated original ACS97 receipts using the exact canonical scene and fixed masks."""
import argparse
import importlib.util
import os
from pathlib import Path
from common import ROOT, cases, episode_path, load_episode, pair_path, read, sha, write
from prepare import OLD


def equivalent(a,b):
    return {k:v for k,v in a.items() if k!='manifest_sha256'} == {k:v for k,v in b.items() if k!='manifest_sha256'}


def old_common():
    spec=importlib.util.spec_from_file_location('historical_two_scene_acs',OLD/'common.py')
    parent=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)
    return parent


def adopt(task):
    historic=old_common()
    copied=0
    for c in cases(task)[:4]:
        i=c['case_id']; new=episode_path(task,'search',i)
        old=historic.episode_path(task,'search',i)
        if new.exists() or not old.is_file():
            continue
        pair=pair_path(task,i)
        old_pair=historic.pair_path(task,i)
        if not equivalent(read(pair), read(old_pair)):
            continue
        r=historic.load_episode(task,'search',i)
        assert r['case']==c and r['schedules_sha256']==sha(ROOT/'SCHEDULES.json')
        projected=dict(r,manifest_sha256=sha(ROOT/'MANIFEST.json'),pair_path=str(pair),pair_sha256=sha(pair),
                       imported_from=dict(receipt=str(old),receipt_sha256=sha(old),pair_sha256=sha(old_pair),
                                          manifest_sha256=sha(OLD/'MANIFEST.json')))
        write(new,projected)
        assert load_episode(task,'search',i) is not None
        copied+=1
    print('PRIOR_ACS_RECEIPTS_IMPORTED',task,copied,flush=True)
    return copied


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task');args=p.parse_args()
    adopt(args.task)
