"""Launch one detached local replay supervisor, safely resumable after interruption."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from run import ROOT, read, write, sha, seal


def main(attempt):
    if not attempt or not all(x.isalnum() or x in '_-' for x in attempt):
        raise ValueError('Invalid attempt identifier')
    seal()
    jobs = ROOT / 'jobs'
    jobs.mkdir(exist_ok=True)
    if (jobs / 'COMPLETE.json').exists():
        raise RuntimeError('Collection already complete')
    with (jobs / 'launch.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for process_dir in Path('/proc').glob('[0-9]*'):
            try:
                arguments = (process_dir/'cmdline').read_bytes().split(b'\0')
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                continue
            if str(ROOT/'collect.py').encode() in arguments:
                raise RuntimeError(('Existing collector must finish before resume', process_dir.name))
        for file in jobs.glob('*/LAUNCH.json'):
            old = read(file)
            cmdline = Path('/proc') / str(old['pid']) / 'cmdline'
            if cmdline.exists() and str(ROOT / 'run.py').encode() in cmdline.read_bytes().split(b'\0'):
                raise RuntimeError(('Existing supervisor', old['pid'], str(file)))
        out = jobs / attempt
        out.mkdir(exist_ok=False)
        with (out / 'worker.log').open('a') as stream:
            process = subprocess.Popen([sys.executable, '-B', '-u', str(ROOT / 'run.py')],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True, env=dict(os.environ))
        receipt = dict(pid=process.pid, attempt=attempt, manifest_sha256=sha(ROOT/'MANIFEST.json'),
                       mode='local_gpu_recorded_action_replay_no_wam', log=str(out/'worker.log'))
        write(out/'LAUNCH.json', receipt)
        print('LOCAL_FEEDBACK_LAUNCHED', receipt, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('attempt')
    main(parser.parse_args().attempt)
