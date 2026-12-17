"""Immutable scene-fix execution amendment; model and selector unchanged."""
from pathlib import Path
BASE=Path('/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2')
OLD=BASE/'trials20'
ROOT=OLD/'scene_fixed_v3'
METHODS={'Full':None,'B_shared_50':60,'B_shared_25':30}
AFFECTED={'dump_bin_bigbin','put_bottles_dustbin'}
CONDITIONS=('demo_clean','demo_randomized')
def excluded(method,task,condition,episode):
    return (task in AFFECTED and condition=='demo_randomized') or (method=='Full' and task=='click_bell' and condition=='demo_randomized' and episode==4)
def excluded_pair(task,condition):return task in AFFECTED and condition=='demo_randomized'
def partitions(tasks,shard):
    assert len(tasks)==50 and shard in (0,1)
    return tasks[shard::2]
