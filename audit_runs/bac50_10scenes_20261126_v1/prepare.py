"""Bind the frozen static policies to ten prospectively selected scenes per task."""
import fcntl
from pathlib import Path
from common import ARMS, EXPERIMENT, PREVIOUS, ROOT, SOURCE, immutable, read, sha

LEGACY_MANIFEST = '33affbd63d387f125c25fdbf352de7f46f25ca72dd1e1c01c263111b70c6cdcd'
BANK_SHA = '6748086cd2e423ec59167e97bf360c367fc2e1059881f4f989a27030dd488ba5'


def prepare():
    (ROOT/'jobs').mkdir(exist_ok=True)
    with (ROOT/'jobs/prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert sha(PREVIOUS/'MANIFEST.json') == LEGACY_MANIFEST
        previous_files = read(PREVIOUS/'MANIFEST.json')['files']
        assert all(sha(path) == checksum for path, checksum in previous_files.items())
        assert sha(EXPERIMENT/'SCHEDULES.json') == read(EXPERIMENT/'CALIBRATION_COMPLETE.json')['schedules_sha256'] == BANK_SHA
        src = read(SOURCE/'PROTOCOL.json')
        old = read(PREVIOUS/'PROTOCOL.json')
        assert src['tasks'] == old['tasks'] and len(src['tasks']) == 50
        assert src['scenes_per_task'] == 10
        for field in ('H','N','replan_steps','sigma_shift','seed','task_seed_starts'):
            assert old[field] == src[field], field
        spec = dict(old, scenes_per_task=10, maximum_rollouts=1000, scene_source=str(SOURCE/'pairs'),
                    source_manifest_sha256=sha(SOURCE/'MANIFEST.json'),
                    previous_manifest_sha256=LEGACY_MANIFEST, schedule_bank_sha256=BANK_SHA)
        immutable(ROOT/'PROTOCOL.json', spec)
        source_cases = read(SOURCE/'CASES.json')['tasks']
        all_cases = {}
        intervals = set()
        for task in spec['tasks']:
            rows = []
            for scene in range(10):
                candidates = [c for c in source_cases[task] if c['scene_id'] == scene]
                assert {c['arm'] for c in candidates} == {'shared50','task97'}
                bounds = {(c['seed_interval_start'], c['seed_interval_end_exclusive']) for c in candidates}
                assert len(bounds) == 1
                start, stop = bounds.pop()
                assert start < stop and (start, stop) not in intervals
                intervals.add((start,stop))
                for arm in ARMS:
                    rows.append(dict(task=task, arm=arm, case_id=len(rows), scene_id=scene,
                                     seed_interval_start=start, seed_interval_end_exclusive=stop))
            all_cases[task] = rows
        ordered = sorted(intervals)
        assert len(ordered)==500 and all(a[1]<=b[0] for a,b in zip(ordered, ordered[1:]))
        immutable(ROOT/'CASES.json', dict(tasks=all_cases))
        files = [*ROOT.glob('*.py'), *ROOT.glob('*.sh'), ROOT/'PROTOCOL.json', ROOT/'CASES.json',
                 PREVIOUS/'MANIFEST.json', SOURCE/'MANIFEST.json', SOURCE/'CASES.json',
                 EXPERIMENT/'SCHEDULES.json', EXPERIMENT/'CALIBRATION_COMPLETE.json']
        immutable(ROOT/'MANIFEST.json',dict(files={str(p):sha(p) for p in sorted(files)},
                  source_manifest_sha256=spec['source_manifest_sha256'],
                  previous_manifest_sha256=LEGACY_MANIFEST))
    print('STATIC_READY',len(all_cases),'tasks, 500 paired scenes per arm',flush=True)


if __name__=='__main__':
    prepare()
