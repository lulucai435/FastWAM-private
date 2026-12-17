"""One lightweight local queue; start only after the current study completes."""
import argparse
import datetime
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from common import ROOT, PARENT, read, write, sha, verify


def live_command(pid, token):
    try:
        cmd = (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
    except FileNotFoundError:
        return False
    return str(token).encode() in cmd


def enqueue(attempt):
    verify()
    root = ROOT / 'jobs' / f'queue_{attempt}'
    assert not root.exists(), 'Use a new queue attempt name'
    assert not (ROOT / 'jobs/COMPLETE.json').exists()
    for receipt in (ROOT / 'jobs').glob('queue_*/QUEUE.json'):
        prior = read(receipt)
        assert not live_command(prior['pid'], ROOT / 'queue_local.py'), 'Queue already active'
    for receipt in (ROOT / 'jobs').glob('*/LAUNCH.json'):
        prior = read(receipt)
        assert not live_command(prior['pid'], ROOT / 'worker.sh'), 'Experiment already active'
    root.mkdir(parents=True)
    with (root / 'supervisor.log').open('a') as stream:
        child = subprocess.Popen([sys.executable, '-u', str(ROOT / 'queue_local.py'), 'run', attempt],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    write(root / 'QUEUE.json', dict(pid=child.pid, attempt=attempt,
        manifest_sha256=sha(ROOT / 'MANIFEST.json'), predecessor=str(PARENT),
        requested_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    print('LOCAL_QUEUE_STARTED', child.pid, root, flush=True)


def run(attempt):
    root = ROOT / 'jobs' / f'queue_{attempt}'
    with (ROOT / 'jobs/queue.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify()
        while True:
            now = datetime.datetime.now(datetime.timezone.utc).isoformat()
            complete = PARENT / 'jobs/COMPLETE.json'
            if not complete.exists():
                write(root / 'STATE.json', dict(status='waiting_for_predecessor', updated_utc=now,
                    predecessor=str(PARENT), condition='Requires COMPLETE.json; no preemption or process termination'))
                time.sleep(30)
                continue
            result = read(complete)
            assert result['status'] == 'complete' and result['rollouts'] == 36
            assert result['manifest_sha256'] == sha(PARENT / 'MANIFEST.json')
            assert result['result_sha256'] == sha(PARENT / 'results/RESULTS.json')
            measurements = subprocess.check_output([
                'nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).splitlines()
            assert len(measurements) == 1
            if int(measurements[0]) >= 600:
                write(root / 'STATE.json', dict(status='waiting_for_idle_gpu', updated_utc=now,
                    memory_used_mib=int(measurements[0])))
                time.sleep(30)
                continue
            from launch_local import main
            main(attempt)
            launch = read(ROOT / 'jobs' / attempt / 'LAUNCH.json')
            write(root / 'STATE.json', dict(status='launched', updated_utc=now,
                worker_pid=launch['pid'], attempt=attempt, predecessor_result_sha256=result['result_sha256']))
            return


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['enqueue', 'run'])
    p.add_argument('attempt')
    args = p.parse_args()
    assert args.attempt and all(c.isalnum() or c in '_-' for c in args.attempt)
    try:
        (enqueue if args.action == 'enqueue' else run)(args.attempt)
    except BaseException as error:
        if args.action == 'run':
            write(ROOT / 'jobs' / f'queue_{args.attempt}' / 'FAILURE.json',
                  dict(error=repr(error), traceback=traceback.format_exc()))
        raise
