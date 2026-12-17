"""Start the sealed local experiment once its assigned CUDA device is available."""
import argparse
import datetime
import fcntl
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from common import ROOT, write, verify


def check_device():
    # Use a fresh process for each attempt so a failed cuInit is not cached.
    probe = """import ctypes, sys
driver = ctypes.CDLL('libcuda.so.1')
rc = driver.cuInit(0)
if rc:
    sys.exit(f'cuInit returned {rc}')
import torch
name = torch.cuda.get_device_name(0)
free, _ = torch.cuda.mem_get_info(0)
print(f'{name}, available {free / 2**30:.1f} GiB')
sys.exit(0 if 'H100' in name and free >= 48 * 2**30 else 1)
"""
    try:
        p = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, timeout=60)
        return p.returncode == 0, (p.stdout + p.stderr).strip()[-600:]
    except subprocess.TimeoutExpired:
        return False, 'Local CUDA probe timed out'


def watch(attempt):
    queue = ROOT / 'jobs' / ('queue_' + attempt)
    with (ROOT/'jobs/gpu_queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify()
        while True:
            ready, detail = check_device()
            state = dict(pid=os.getpid(), host=socket.gethostname(), gpu_check=detail,
                         updated=datetime.datetime.now().astimezone().isoformat())
            if ready:
                from launch_local import main
                main(attempt)
                write(queue/'STATE.json', dict(**state, status='worker_launched'))
                return
            write(queue/'STATE.json', dict(**state, status='waiting_for_local_gpu'))
            time.sleep(60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('attempt')
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    if not args.attempt or not all(c.isalnum() or c in '_-' for c in args.attempt):
        parser.error('Invalid attempt name')
    if args.watch:
        watch(args.attempt)
    else:
        verify()
        folder = ROOT / 'jobs' / ('queue_' + args.attempt)
        folder.mkdir(parents=True, exist_ok=False)
        env = dict(os.environ, NVIDIA_DRIVER_CAPABILITIES='all')
        env['LD_LIBRARY_PATH'] = '/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:' + env.get('LD_LIBRARY_PATH', '')
        with (folder/'queue.log').open('a') as log:
            child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), args.attempt, '--watch'],
                                     env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        write(folder/'QUEUE.json', dict(pid=child.pid, host=socket.gethostname(), attempt=args.attempt))
        print('LOCAL_QUEUE_STARTED', child.pid, folder)
