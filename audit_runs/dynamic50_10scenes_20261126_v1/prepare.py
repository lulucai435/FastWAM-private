"""Bind three frozen dynamic-study arms to the ACS study's 500 shared scenes."""
import argparse
import ast
import fcntl
import importlib.util
from common import ROOT, SOURCE, LEGACY, case, pair_path, canonical_pair, episode_path, read, sha, write


def immutable(path, value):
    if path.exists():
        assert read(path) == value, f'Frozen artifact differs: {path}'
    else:
        write(path, value)


def prepare():
    parent = read(LEGACY/'PROTOCOL.json')
    shared = read(SOURCE/'PROTOCOL.json')
    for key in ('tasks','legacy_tasks','expansion_tasks','task_seed_starts','seed_stride','max_seed_candidates'):
        assert shared[key] == parent[key], key
    assert len(parent['tasks']) == 50 and shared['scenes_per_task'] == 10
    assert parent['arms'] == ['fixed97','action_budget','rgb_action_budget']
    design = dict(parent,scenes_per_task=10,maximum_rollouts=1500,
                  task_method_timeout_seconds=86400,phase_timeout_seconds=86400,
                  scene_source=str(SOURCE/'pairs'),source_manifest_sha256=sha(SOURCE/'MANIFEST.json'))
    design.pop('shards')
    by_task = {}
    intervals = set()
    for task in design['tasks']:
        rows = []
        for scene in range(10):
            start = design['task_seed_starts'][task] + design['seed_stride']*scene
            assert start not in intervals
            intervals.add(start)
            for offset,arm in enumerate(design['arms']):
                rows.append(dict(task=task,scene_id=scene,case_id=3*scene+offset,arm=arm,name=arm,
                                 pair_index=scene,control_index=3*scene,seed_interval_start=start,
                                 seed_interval_end_exclusive=start+design['max_seed_candidates']))
        by_task[task] = rows
    assert len(intervals) == 500
    for _,seed in read(LEGACY/'SELECTORS.json')['train_scene_seeds']:
        assert not any(start <= seed < start+design['max_seed_candidates'] for start in intervals)
    immutable(ROOT/'PROTOCOL.json',design)
    immutable(ROOT/'CASES.json',dict(tasks=by_task))
    legacy_manifest = read(LEGACY/'MANIFEST.json')['files']
    for name in ('SELECTORS.json','SCHEDULES.json','budget_router.py','learned_controller.py',
                 'sr_adapter.py','phase_features.py','robotwin_root/script/eval_policy.py'):
        assert sha(ROOT/name) == legacy_manifest[str(LEGACY/name)], name
    paths = {*ROOT.glob('*.py'),*ROOT.glob('*.sh'),*(ROOT/'robotwin_root/script').glob('*.py'),
             ROOT/'PROTOCOL.json',ROOT/'CASES.json',ROOT/'SELECTORS.json',ROOT/'SCHEDULES.json',
             LEGACY/'MANIFEST.json',LEGACY/'common.py',LEGACY/'CASES.json',LEGACY/'PROTOCOL.json',
             SOURCE/'MANIFEST.json',SOURCE/'PROTOCOL.json'}
    for p in paths:
        if p.suffix == '.py':
            ast.parse(p.read_text(),filename=str(p))
    immutable(ROOT/'MANIFEST.json',dict(files={str(p):sha(p) for p in sorted(paths)},
              scope='50 native tasks x 10 canonical scenes x 3 frozen dynamic-study arms'))


def import_history(task):
    spec = importlib.util.spec_from_file_location('legacy_dynamic_common',LEGACY/'common.py')
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    copied = matched = 0
    for scene in range(2):
        index = scene*3
        if not pair_path(task,index).exists():
            continue
        new_pair = canonical_pair(task,index)
        old_pair = old.canonical_pair(task,index)
        assert old_pair
        old_state = dict(old_pair)
        new_state = dict(new_pair)
        old_state.pop('manifest_sha256')
        new_state.pop('manifest_sha256')
        if old_state != new_state:
            continue
        matched += 1
        for offset in range(3):
            i = index + offset
            out = episode_path(task,'search',i)
            if out.exists():
                continue
            receipt = old.load_episode(task,'search',i)
            assert receipt is not None and receipt['case'] == case(task,i)
            old_file = old.episode_path(task,'search',i)
            imported = dict(receipt,manifest_sha256=sha(ROOT/'MANIFEST.json'),
                            pair_path=str(pair_path(task,i)),pair_sha256=sha(pair_path(task,i)),
                            reused_from=dict(receipt_path=str(old_file),receipt_sha256=sha(old_file),
                                manifest_sha256=receipt['manifest_sha256'],pair_sha256=receipt['pair_sha256']))
            write(out,imported)
            copied += 1
    return matched,copied


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--import-available',action='store_true')
    args = parser.parse_args()
    (ROOT/'jobs').mkdir(exist_ok=True)
    with (ROOT/'jobs/prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        prepare()
    if args.import_available:
        from analyze import analyze
        totals = [0,0]
        for task in read(ROOT/'PROTOCOL.json')['tasks']:
            directory = ROOT/'jobs'/task
            directory.mkdir(parents=True,exist_ok=True)
            with (directory/'worker.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                matched,copied = import_history(task)
                totals[0] += matched
                totals[1] += copied
                analyze(task)
        print('LEGACY_REUSE',totals,flush=True)
