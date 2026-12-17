"""Launch one resumable local GPU supplemental-feature collection worker."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
from run_common import ROOT, read, write, sha, verify


def main(attempt):
    if not attempt or not all(c.isalnum() or c in '_-' for c in attempt):
        raise ValueError('Invalid attempt name')
    verify()
    if (ROOT / 'features_supplement/COMPLETE.json').exists():
        raise RuntimeError('Supplement collection already completed')
    (ROOT / 'jobs').mkdir(exist_ok=True)
    with (ROOT / 'jobs/launch.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for receipt in (ROOT / 'jobs').glob('*/LAUNCH.json'):
            prior = read(receipt)
            try:
                command = (Path('/proc') / str(prior['pid']) / 'cmdline').read_bytes().split(b'\0')
            except FileNotFoundError:
                continue
            if str(ROOT / 'worker.sh').encode() in command:
                raise RuntimeError(f"Existing worker PID {prior['pid']}")
        out = ROOT / 'jobs' / attempt
        if out.exists():
            raise RuntimeError('Use a new attempt name')
        out.mkdir()
        with (out / 'supervisor.log').open('a') as stream:
            process = subprocess.Popen(['bash', str(ROOT / 'worker.sh'), attempt],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                stderr=subprocess.STDOUT, start_new_session=True)
        write(out / 'LAUNCH.json', dict(pid=process.pid, attempt=attempt,
            manifest_sha256=sha(ROOT / 'MANIFEST.json'),
            mode='local_low97_supplement_collection_only'))
        print('LOCAL_WORKER_QUEUED', process.pid, out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('attempt')
    main(parser.parse_args().attempt)
