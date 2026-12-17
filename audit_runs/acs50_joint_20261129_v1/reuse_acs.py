"""Import validated shared97/task97 episode references from the no-prefix run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'acs50_noprefix_10scenes_20261126_v1'
sys.path.insert(0, str(OLD))
import common

ARM = {'shared50': 'shared97', 'task97': 'task97'}
original_sha = common.sha


@lru_cache(maxsize=12000)
def sha_version(path, inode, size, mtime_ns, ctime_ns):
    return original_sha(path)


def cached_sha(path):
    path = Path(path)
    st = path.stat()
    return sha_version(path, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def import_case(task, spec):
    old_arm = spec['arm']
    scene = spec['scene_id']
    arm = ARM[old_arm]
    path = common.episode_path(task, 'search', spec['case_id'])
    pointer = ROOT/'reuse'/arm/task/f'{scene:04d}.json'
    if not path.exists():
        if pointer.exists():
            raise RuntimeError(f'Referenced episode vanished: {pointer}')
        return 0
    digest = cached_sha(path)
    record = common.load_episode(task, 'search', spec['case_id'])
    mask_sha = common.masks(task)[old_arm]['mask_sha256']
    assert record['schedules_sha256'] == cached_sha(OLD/'SCHEDULES.json')
    assert record['controller'] == 'static_no_prefix_shared50_or_matched_task_mask'
    assert (record['H'], record['N'], record['replan_steps']) == (32, 10, 8)
    assert type(record['success']) is bool
    assert cached_sha(path) == digest
    item = dict(arm=arm, task=task, scene=scene, success=record['success'],
                source=str(path), source_sha256=digest, pair_sha256=record['pair_sha256'],
                mask_sha256=mask_sha)
    if pointer.is_file():
        if common.read(pointer) != item:
            raise RuntimeError(f'Existing reuse record conflicts: {pointer}')
    else:
        common.write(pointer, item)
    return 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task')
    parser.add_argument('--arm', choices=tuple(ARM.values()))
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()
    common.sha = cached_sha
    common.verify()
    bank = common.read(ROOT/'bank/SCHEDULES.json')
    assert bank['by_budget']['97']['mask'] == common.schedule_bank()['shared50']['mask']
    assert bank['calibration']['shared97_reference_sha256'] == cached_sha(OLD/'SCHEDULES.json')
    tasks = common.protocol()['tasks']
    if args.task and args.task not in tasks:
        parser.error(f'Unknown task {args.task}')
    selected = [args.task] if args.task else tasks
    totals = {arm: 0 for arm in ARM.values()}
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        jobs = [(ARM[spec['arm']], pool.submit(import_case, task, spec))
                for task in selected for spec in common.cases(task)
                if args.arm is None or args.arm == ARM[spec['arm']]]
        for arm, future in jobs:
            totals[arm] += future.result()
    print('VERIFIED_REFERENCES', totals, flush=True)


if __name__ == '__main__':
    main()
