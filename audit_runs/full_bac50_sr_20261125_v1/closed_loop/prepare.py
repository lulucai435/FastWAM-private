"""Freeze scene design, then bind scoring to the completed native BAC schedule bank."""
import argparse
import ast
import fcntl
from pathlib import Path
from cohort import native_inventory
from common import ARMS, BASE, EXPERIMENT, ROOT, SOURCE, existing_pair, immutable, read, sha


def design():
    old = read(SOURCE/'PROTOCOL.json')
    spec = {k:old[k] for k in ('tasks','legacy_tasks','expansion_tasks','scenes_per_task','seed',
        'task_seed_starts','seed_stride','max_seed_candidates','H','N','replan_steps','sigma_shift',
        'task_method_timeout_seconds','domain')}
    assert len(spec['tasks']) == len(set(spec['tasks'])) == 50 and spec['scenes_per_task'] == 2
    spec.update(arms=list(ARMS), maximum_rollouts=200, source_manifest_sha256=sha(SOURCE/'MANIFEST.json'),
                scene_source=str(SOURCE/'pairs'),config='demo_clean',instruction_type='unseen',
                native_success='environment.eval_success before native step limit',
                full_backend='released eager FastWAM',
                bac_backend='per-task ACS + BUA on action submodules, synchronized optimized dispatcher')
    old_cases = read(SOURCE/'CASES.json')['tasks']
    rows={}
    for task in spec['tasks']:
        rows[task]=[]
        for scene in range(2):
            originals=[x for x in old_cases[task] if x['scene_id']==scene]
            assert {x['arm'] for x in originals} == {'shared50','task97'}
            limits={(x['seed_interval_start'], x['seed_interval_end_exclusive']) for x in originals}
            assert len(limits)==1
            start,end=limits.pop()
            for i,arm in enumerate(ARMS):
                rows[task].append(dict(task=task,arm=arm,case_id=scene*len(ARMS)+i,scene_id=scene,
                                       seed_interval_start=start,seed_interval_end_exclusive=end))
    immutable(ROOT/'PROTOCOL.json',spec)
    immutable(ROOT/'CASES.json',dict(tasks=rows))
    return spec


def seal(spec):
    from bac_workload import workload_for_arm
    completion = EXPERIMENT/'CALIBRATION_COMPLETE.json'
    schedules = EXPERIMENT/'SCHEDULES.json'
    receipt, bank = read(completion),read(schedules)
    assert receipt['schedules_sha256'] == sha(schedules)
    assert receipt['states']==1200 and receipt['episodes']==400 and receipt['tasks']==50
    calibration_inputs = SOURCE.parent/'inputs/calibration/INPUTS.json'
    cohort = SOURCE.parent/'COHORT.json'
    calibration_protocol = EXPERIMENT/'CALIBRATION_PROTOCOL.json'
    for name, path in [('inputs_sha256', calibration_inputs), ('cohort_sha256', cohort),
                       ('protocol_sha256', calibration_protocol)]:
        assert bank[name] == receipt[name] == sha(path), name
    assert set(bank['by_task'])==set(spec['tasks'])
    for task,entry in bank['by_task'].items():
        assert (entry['task'],entry['episodes'],entry['states']) == (task,8,24)
        assert entry['protocol_sha256'] == receipt['protocol_sha256']
        work = workload_for_arm('bac75',entry)
        assert work['pre_bua_refreshed_submodules'] == 291
        assert sum(work['refreshed_by_kind'].values()) == work['refreshed_submodules']
    assert workload_for_arm('full300')['refreshed_submodules']==900
    source_files = read(SOURCE/'MANIFEST.json')['files']
    assert all(sha(p)==h for p,h in source_files.items())
    files = [*ROOT.glob('*.py'),*ROOT.glob('*.sh'),EXPERIMENT/'bac_workload.py',
             ROOT/'PROTOCOL.json',ROOT/'CASES.json',SOURCE/'MANIFEST.json',schedules,completion,
             calibration_inputs,cohort,calibration_protocol,
             BASE/'BASE_EXECUTION_MANIFEST.json',BASE/'runtime.py',BASE/'legacy_runtime.py',BASE/'model_io.py',
             BASE.parent/'video_refresh_20261021_v1/video_policy.py',
             BASE.parent/'full_bac_20261021_v1/bac_runtime.py']
    for p in files:
        if p.suffix=='.py':
            ast.parse(p.read_text(),filename=str(p))
    immutable(ROOT/'MANIFEST.json',dict(files={str(p):sha(p) for p in sorted(set(files))},
                                        scene_source_sha256=spec['source_manifest_sha256']))


def main(preflight):
    (ROOT/'jobs').mkdir(exist_ok=True)
    with (ROOT/'jobs/prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        spec=design()
        assert native_inventory()['tasks']==50
        ready=sum(existing_pair(t,i) is not None for t in spec['tasks'] for i in range(2))
        print('SOURCE_PAIR_DESIGN',len(spec['tasks']), 'tasks; 100 same-scene pairs; published',ready,flush=True)
        if not preflight:
            seal(spec)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--preflight',action='store_true')
    main(ap.parse_args().preflight)
