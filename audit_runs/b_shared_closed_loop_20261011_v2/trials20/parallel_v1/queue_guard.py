"""Serialize each benchmark across resource pools using one AFS advisory lock.

Never remove lock files: all workers must lock the same inode. The inherited
descriptor keeps the lock held if this supervisor exits before its direct child.
An allocation that loses the race exits without touching evaluation outputs.
"""
import argparse
import fcntl
import json
import os
import socket
import subprocess
import time
from pathlib import Path

ROOT=Path('/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2/trials20')

def run(benchmark,attempt,command):
    assert benchmark in ('Full','B_shared_50','B_shared_25') and command
    assert attempt and all(c.isalnum() or c in '_-' for c in attempt)
    locks=ROOT/'parallel_v1'/'queue_locks';locks.mkdir(exist_ok=True)
    output=ROOT/'attempts'/attempt;output.mkdir(parents=True,exist_ok=True)
    metadata={'benchmark':benchmark,'attempt':attempt,'host':socket.gethostname(),
              'pid':os.getpid(),'start_unix':time.time(),'command':command}
    with (locks/f'{benchmark}.lock').open('a+') as handle:
        try:fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            metadata['status']='SKIPPED_DUPLICATE_ALLOCATION'
            (output/'QUEUE_GUARD.json').write_text(json.dumps(metadata,indent=2)+'\n')
            print(json.dumps(metadata),flush=True)
            return 0
        metadata['status']='LOCK_ACQUIRED'
        (output/'QUEUE_GUARD.json').write_text(json.dumps(metadata,indent=2)+'\n')
        print(json.dumps(metadata),flush=True)
        code=subprocess.call(command,pass_fds=(handle.fileno(),))
        metadata.update(status='WORKER_EXITED',returncode=code,end_unix=time.time())
        (output/'QUEUE_GUARD.json').write_text(json.dumps(metadata,indent=2)+'\n')
        return code

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('benchmark');p.add_argument('attempt')
    p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
    cmd=a.command[1:] if a.command[:1]==['--'] else a.command
    raise SystemExit(run(a.benchmark,a.attempt,cmd))
