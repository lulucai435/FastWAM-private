"""Freeze the expanded public seed intervals and project earlier immutable paired scenes."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path
from common import ROOT, cases, masks, protocol, read, sha, verify, write

OLD = ROOT.parent / 'task_terminal97_all50_20261125_v1/closed_loop'
DYNAMIC = ROOT.parent / 'cross_task_dynamic_sr_20261125_v1'


def immutable(path, data):
    if path.is_file():
        if read(path) != data:
            raise ValueError(f'Conflicting immutable artifact: {path}')
    else:
        write(path, data)


def design():
    p = read(OLD/'PROTOCOL.json')
    assert len(p['tasks']) == 50 and p['scenes_per_task'] == 2 and p['arms'] == ['shared50', 'task97']
    p.update(scenes_per_task=10, maximum_rollouts=1000,
             task_method_timeout_seconds=18*3600, phase_timeout_seconds=20*3600,
             prior_manifest_sha256=sha(OLD/'MANIFEST.json'))
    old_cases = read(OLD/'CASES.json')['tasks']
    rows, intervals = {}, []
    for task in p['tasks']:
        rows[task] = []
        for scene in range(10):
            start = p['task_seed_starts'][task] + p['seed_stride'] * scene
            end = start + p['max_seed_candidates']
            intervals.append((start,end))
            for offset, arm in enumerate(p['arms']):
                i = scene*2+offset
                row = dict(task=task, scene_id=scene, case_id=i, arm=arm, name=arm, pair_index=scene,
                           control_index=scene*2, seed_interval_start=start, seed_interval_end_exclusive=end)
                if scene < 2:
                    assert row == old_cases[task][i]
                rows[task].append(row)
    intervals.sort()
    assert len(intervals) == 500 and all(x[1]<=y[0] for x,y in zip(intervals,intervals[1:]))
    immutable(ROOT/'PROTOCOL.json',p)
    immutable(ROOT/'CASES.json',dict(tasks=rows))


def freeze_sources():
    out = ROOT/'PAIR_SOURCES.json'
    if out.is_file():
        return
    sources = {}
    for task in protocol()['tasks']:
        choices = []
        for scene in range(2):
            name = Path('pairs')/task/f'{scene:04d}.json'
            parent = OLD if (OLD/name).is_file() else DYNAMIC
            source = parent/name
            pair = read(source)
            receipt = sha(source)
            assert pair['manifest_sha256']==sha(parent/'MANIFEST.json')
            assert pair['task']==task and pair['episode_id']==scene
            spec = cases(task)[2*scene]
            assert spec['seed_interval_start']<=pair['scene_seed']<spec['seed_interval_end_exclusive']
            assert pair['admission']=='native_expert_before_any_policy_rollout'
            events = [e for e in (read_events(source.parent/'ADMISSION.jsonl'))
                      if e['scene_id']==scene and e['scene_seed']==pair['scene_seed']
                      and e['event']=='canonical_saved' and e['detail']==receipt]
            assert len(events)==1 and events[0]['policy_outcome_used_for_selection'] is False
            choices.append(dict(path=str(source),sha256=receipt))
        sources[task]=choices
    immutable(out, sources)


def read_events(path):
    import json
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def seal():
    source = read(OLD/'MANIFEST.json')
    assert all(sha(f)==h for f,h in source['files'].items())
    assert sha(OLD.parent/'SCHEDULES.json')==sha(ROOT/'SCHEDULES.json')
    for task in protocol()['tasks']:
        for sched in masks(task).values():
            mask=sched['mask']
            assert len(mask)==10 and all(len(row)==30 for row in mask)
            assert sum(row.count(False) for row in mask)==97
    inputs = [*ROOT.glob('*.py'), *ROOT.glob('*.sh'), ROOT/'PROTOCOL.json', ROOT/'CASES.json',
              ROOT/'PAIR_SOURCES.json', ROOT/'SCHEDULES.json', OLD/'MANIFEST.json', DYNAMIC/'MANIFEST.json',
              OLD/'robotwin_root/script/eval_policy.py', ROOT/'robotwin_root/script/eval_policy.py', ROOT/'robotwin_root/script/test_render.py']
    files={str(path):sha(path) for path in inputs}
    immutable(ROOT/'MANIFEST.json',dict(files=files,scope='50 tasks x 10 canonical scenes x 2 static ACS97 arms'))


def populate():
    manifest=sha(ROOT/'MANIFEST.json')
    counters=Counter()
    for task, sources in read(ROOT/'PAIR_SOURCES.json').items():
        for i,ref in enumerate(sources):
            src=Path(ref['path'])
            assert sha(src)==ref['sha256']
            pair=read(src)
            immutable(ROOT/'pairs'/task/f'{i:04d}.json',dict(pair,manifest_sha256=manifest))
            counters[src.parents[2].name]+=1
    print('CANONICAL_EXISTING_SCENES',sum(counters.values()),dict(counters),flush=True)


def main():
    (ROOT/'jobs').mkdir(exist_ok=True)
    with (ROOT/'jobs/prepare.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        design()
        freeze_sources()
        seal()
        populate()
        print('FROZEN',sha(ROOT/'MANIFEST.json'),'50 tasks, 500 paired scenes, 1000 ACS rollouts',flush=True)


if __name__ == '__main__':
    main()
