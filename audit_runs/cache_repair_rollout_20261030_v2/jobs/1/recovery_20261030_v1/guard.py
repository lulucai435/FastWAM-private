"""Protect existing episodes and archive interrupted output around sealed worker1."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from datetime import datetime, timezone

RECOVERY = Path(__file__).resolve().parent
ROOT = RECOVERY.parents[2]
sys.path.insert(0, str(ROOT))
import run_common as common
from gpu_preflight import check_complete


def verify():
    manifest = common.read(RECOVERY / 'MANIFEST.json')
    for filename, expected in manifest['files'].items():
        assert common.sha(filename) == expected, filename
    inventory = common.read(RECOVERY / 'INVENTORY.json')
    assert common.sha(ROOT / 'MANIFEST.json') == inventory['experiment_manifest_sha256']
    check_complete()
    for filename, expected in inventory['protected_files'].items():
        assert common.sha(filename) == expected, f'Protected file changed: {filename}'
    for item in inventory['completed_episodes']:
        row = common.load_episode(item['task'], item['method'], item['episode_id'])
        assert row is not None
    return inventory


def archive_partial(inventory):
    for filename, expected in inventory['partial_files'].items():
        source = Path(filename)
        assert common.sha(source) == expected, f'Partial file changed before archive: {source}'
        destination = RECOVERY / 'archive' / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(source, destination)
        assert common.sha(destination) == expected, destination
    # Originals stay in place until the sealed worker truncates the partial plan
    # trace and overwrites its unfinished video. No completed output is removed.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'prepare', 'finish'))
    parser.add_argument('--worker-exit-code', type=int)
    args = parser.parse_args()
    if args.mode == 'finish':
        assert args.worker_exit_code is not None
        try:
            inventory = verify()
            for filename, expected in inventory['partial_files'].items():
                archived = RECOVERY / 'archive' / Path(filename).relative_to(ROOT)
                assert common.sha(archived) == expected, archived
        except BaseException as error:
            common.write(RECOVERY / 'FINISH.json', dict(
                worker_exit_code=args.worker_exit_code, protected_files_unchanged=False,
                error=repr(error), utc=datetime.now(timezone.utc).isoformat()))
            raise
        common.write(RECOVERY / 'FINISH.json', dict(
            worker_exit_code=args.worker_exit_code, protected_files_unchanged=True,
            archived_partial_files_unchanged=True, utc=datetime.now(timezone.utc).isoformat()))
        print('RECOVERY_PROTECTED_OUTPUTS_UNCHANGED', len(inventory['protected_files']), flush=True)
        return
    inventory = verify()
    for filename, expected in inventory['partial_files'].items():
        assert common.sha(filename) == expected, filename
    if args.mode == 'prepare':
        assert not (RECOVERY / 'STARTED.json').exists(), 'One explicit recovery attempt only'
        archive_partial(inventory)
        common.write(RECOVERY / 'STARTED.json', dict(
            pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat(),
            inventory_sha256=common.sha(RECOVERY / 'INVENTORY.json'),
            recovery_manifest_sha256=common.sha(RECOVERY / 'MANIFEST.json'),
            completed_episodes=len(inventory['completed_episodes']),
            archived_partial_files=len(inventory['partial_files'])))
    print('RECOVERY_GUARD_PASS', args.mode, len(inventory['completed_episodes']), flush=True)


if __name__ == '__main__':
    main()
