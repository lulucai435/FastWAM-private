"""Launch the isolated local GPU collector and CPU quality-head analysis."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
from quality_common import ROOT, read, write, sha, verify


def main(attempt):
    assert attempt and all(c.isalnum() or c in '_-' for c in attempt)
    verify()
    if (ROOT / 'jobs/COMPLETE.json').exists():
        raise RuntimeError('Experiment already completed')
    (ROOT / 'jobs').mkdir(exist_ok=True)
    with (ROOT / 'jobs/launch.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for receipt in (ROOT / 'jobs').glob('*/LAUNCH.json'):
            prior = read(receipt)
            try:
                os.kill(prior['pid'], 0)
            except ProcessLookupError:
                continue
            command = (Path('/proc') / str(prior['pid']) / 'cmdline').read_bytes().split(b'\0')
            if str(ROOT / 'worker.sh').encode() in command:
                raise RuntimeError(f"Existing worker PID {prior['pid']}")
        out = ROOT / 'jobs' / attempt
        assert not out.exists(), 'Use a new attempt name'
        out.mkdir()
        with (out / 'supervisor.log').open('a') as stream:
            process = subprocess.Popen(['bash', str(ROOT / 'worker.sh'), attempt],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True)
        write(out / 'LAUNCH.json', dict(pid=process.pid, attempt=attempt,
            manifest_sha256=sha(ROOT / 'MANIFEST.json'),
            mode='local_frozen_paired_candidate_quality_feasibility'))
        print('LOCAL_WORKER_QUEUED', process.pid, out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('attempt')
    main(parser.parse_args().attempt)
