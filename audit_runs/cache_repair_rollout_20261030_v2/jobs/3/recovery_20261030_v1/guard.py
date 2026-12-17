"""Protect completed Global60 outputs around the unchanged sealed shard3 worker."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sys

RECOVERY = Path(__file__).resolve().parent
ROOT = RECOVERY.parents[2]
ARCHIVE_BASE = ROOT.parent
sys.path.insert(0, str(ROOT))
import run_common as common
from gpu_preflight import check_complete


def archive_path(filename):
    # Global60 lives beside ROOT, not inside it. Preserve its distinct audit root.
    return RECOVERY / 'archive' / Path(filename).relative_to(ARCHIVE_BASE)


def verify():
    manifest = common.read(RECOVERY / 'MANIFEST.json')
    for filename, digest in manifest['files'].items():
        assert common.sha(filename) == digest, filename
    inventory = common.read(RECOVERY / 'INVENTORY.json')
    assert common.sha(ROOT / 'MANIFEST.json') == inventory['experiment_manifest_sha256']
    check_complete()
    for filename, digest in inventory['protected_files'].items():
        assert common.sha(filename) == digest, f'Protected file changed: {filename}'
    for item in inventory['completed_episodes']:
        row = common.load_episode(item['task'], item['method'], item['episode_id'])
        assert row is not None
    assert not (set(inventory['partial_files']) & set(inventory['protected_files']))
    return inventory


def verify_start_snapshot(inventory):
    for method, tasks in inventory['observed_episode_ids'].items():
        for task, expected in tasks.items():
            actual = [i for i in range(20) if common.episode_path(task, method, i).exists()]
            assert actual == expected, f'Another writer changed {task}/{method}; refresh recovery inventory'
    for filename, digest in inventory['partial_files'].items():
        assert common.sha(filename) == digest, f'Partial file changed before archive: {filename}'


def archive_partial(inventory):
    for filename, digest in inventory['partial_files'].items():
        source, destination = Path(filename), archive_path(filename)
        assert common.sha(source) == digest, source
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(source, destination)
        assert common.sha(destination) == digest, destination
    # The original shared RUNTIME and unfinished episode17 artifacts remain for
    # the sealed global60_resume.py to archive again before its evaluator writes.


def verify_archived_partials(inventory):
    for filename, digest in inventory['partial_files'].items():
        assert common.sha(archive_path(filename)) == digest, archive_path(filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'prepare', 'finish'))
    parser.add_argument('--worker-exit-code', type=int)
    args = parser.parse_args()
    if args.mode == 'finish':
        assert args.worker_exit_code is not None
        try:
            inventory = verify()
            verify_archived_partials(inventory)
            if args.worker_exit_code == 0:
                assert common.read(ROOT / 'jobs/3/COMPLETE.json')['rollouts'] == 120
                assert common.read(ROOT / 'jobs/global60_baseline/COMPLETE.json')['rollouts'] == 20
        except BaseException as error:
            common.write(RECOVERY / 'FINISH.json', dict(worker_exit_code=args.worker_exit_code,
                protected_files_unchanged=False, error=repr(error), utc=datetime.now(timezone.utc).isoformat()))
            raise
        common.write(RECOVERY / 'FINISH.json', dict(worker_exit_code=args.worker_exit_code,
            protected_files_unchanged=True, archived_partial_files_unchanged=True,
            completed_global60_episodes_preserved=17, utc=datetime.now(timezone.utc).isoformat()))
        print('RECOVERY_PROTECTED_OUTPUTS_UNCHANGED', len(inventory['protected_files']), flush=True)
        return
    inventory = verify()
    verify_start_snapshot(inventory)
    if args.mode == 'prepare':
        assert not (RECOVERY / 'STARTED.json').exists(), 'One explicit recovery attempt only'
        archive_partial(inventory)
        common.write(RECOVERY / 'STARTED.json', dict(pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat(),
            inventory_sha256=common.sha(RECOVERY / 'INVENTORY.json'),
            recovery_manifest_sha256=common.sha(RECOVERY / 'MANIFEST.json'),
            completed_episodes=len(inventory['completed_episodes']),
            archived_partial_files=len(inventory['partial_files'])))
    print('RECOVERY_GUARD_PASS', args.mode, len(inventory['completed_episodes']), flush=True)


if __name__ == '__main__':
    main()
