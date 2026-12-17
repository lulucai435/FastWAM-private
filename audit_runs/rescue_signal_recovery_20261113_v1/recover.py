"""Resume the authorized experiment chain after all old processes disappeared.

Prioritize the fixed, already sealed single-plan success guards and frozen-rule
confirmation, then resume the two remaining rescue tasks. No threshold changes.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent
AUDITS=ROOT.parent
DISCOVERY=AUDITS/'rescue_signal_20261112_v1'
SOURCE=AUDITS/'low97_rescue_20261112_v2'
GUARD=AUDITS/'rescue_signal_guards_20261112_v1'
PYTHON=Path('/data/code/FastWAM/.venv/bin/python')
sys.path.insert(0,str(DISCOVERY))
from confirmation_queue import prepare_batch, active_workers
from rescue_common import read, write, sha


def run(cmd,log,deadline_seconds):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as stream:
        p=subprocess.Popen([str(x) for x in cmd],cwd=ROOT,stdin=subprocess.DEVNULL,
                           stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        started=time.monotonic()
        while True:
            write(ROOT/'jobs/PROGRESS.json',dict(command=[str(x) for x in cmd],child_pid=p.pid,
                  log=str(log),elapsed_s=round(time.monotonic()-started),updated_unix=time.time()))
            try:code=p.wait(timeout=20);break
            except subprocess.TimeoutExpired:
                if time.monotonic()-started>deadline_seconds:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=30)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                    raise TimeoutError(str(cmd))
    assert code==0,(code,str(log))


def idle():
    workers=active_workers()
    assert not workers,workers
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
    assert len(rows)==1 and int(rows[0])<600,rows


def resume_source():
    if (SOURCE/'jobs/COMPLETE.json').exists():return
    idle()
    run([PYTHON,SOURCE/'launch_local.py','local_resume_20261113_01'],ROOT/'jobs/source_resume.log',120)
    receipt=read(SOURCE/'jobs/local_resume_20261113_01/LAUNCH.json')
    write(ROOT/'jobs/SOURCE_RESUMED.json',receipt)


def main():
    for p,h in read(ROOT/'MANIFEST.json')['files'].items():assert sha(p)==h,p
    for p,h in read(DISCOVERY/'QUEUE_MANIFEST.json')['files'].items():assert sha(p)==h,p
    # Reuse the old queue lock so a mistakenly relaunched old supervisor cannot
    # race this priority order. Individual workers retain their own locks.
    with (DISCOVERY/'jobs/queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        idle()
        write(DISCOVERY/'jobs/QUEUE_SUPERSEDED.json',dict(replacement=str(ROOT),
              reason='All previous workers absent; guard and frozen-rule confirmation moved before remaining long rescue tasks',
              original_rules_sha256=sha(DISCOVERY/'FROZEN_RULES.json'),updated_unix=time.time()))
        try:
            if not (GUARD/'jobs/COMPLETE.json').exists():
                run(['bash',ROOT/'run_guards.sh','local_20261113_01'],ROOT/'jobs/guards_supervisor.log',11200)
            assert (GUARD/'jobs/COMPLETE.json').exists()
            batches=[]
            for source,name in [(SOURCE,'rescue_signal_confirmation_20261112_v1'),
                                (GUARD,'rescue_signal_guard_confirmation_20261112_v1')]:
                idle()
                dest,n=prepare_batch(source,name)
                if n:
                    run(['bash',dest/'worker.sh','local_20261113_01'],dest/'jobs/queue_supervisor.log',1800)
                    assert (dest/'results/CONFIRMATION_COMPLETE.json').exists()
                else:write(dest/'results/NO_NEW_STATES.json',dict(states=0))
                batches.append(dict(root=str(dest),states=n))
            write(ROOT/'jobs/CONFIRMATION_COMPLETE.json',dict(batches=batches,
                  frozen_rules_sha256=sha(DISCOVERY/'FROZEN_RULES.json')))
        finally:
            resume_source()
        write(ROOT/'jobs/COMPLETE.json',dict(status='guards_and_frozen_confirmation_finished_rescue_resumed'))


if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(ROOT/'jobs/FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
