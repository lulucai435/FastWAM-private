"""Collect and validate the frozen current snapshot, then resume authorized work."""
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback
from rescue_common import ROOT,read,write,sha

AUDITS=ROOT.parent
DISCOVERY=AUDITS/'rescue_signal_20261112_v1'
SOURCE=AUDITS/'low97_rescue_20261112_v2'
GUARD=AUDITS/'rescue_signal_guards_20261112_v1'
PYTHON='/data/code/FastWAM/.venv/bin/python'


def run(cmd,log,timeout):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as stream:
        p=subprocess.Popen([str(x) for x in cmd],cwd=ROOT,stdin=subprocess.DEVNULL,
                           stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        started=time.monotonic()
        while True:
            write(ROOT/'jobs/SUPERVISOR_PROGRESS.json',dict(stage='run',command=[str(x) for x in cmd],pid=p.pid,
                  log=str(log),elapsed_s=round(time.monotonic()-started),updated_unix=time.time()))
            try:code=p.wait(timeout=20);break
            except subprocess.TimeoutExpired:
                if time.monotonic()-started>timeout:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=30)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                    raise TimeoutError(str(cmd))
    assert code==0,(code,str(log))


def main():
    for p,h in read(ROOT/'MANIFEST.json')['files'].items():assert sha(p)==h,p
    with (DISCOVERY/'jobs/queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Current guard model is already loaded and has at most two short
        # cases left. Preserve it instead of throwing away the active rollout.
        started=time.monotonic()
        while True:
            with (GUARD/'jobs/worker.lock').open('a') as guard_lock:
                try:fcntl.flock(guard_lock,fcntl.LOCK_EX|fcntl.LOCK_NB);busy=False
                except BlockingIOError:busy=True
            used=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
            assert len(used)==1
            if not busy and int(used[0])<600:break
            write(ROOT/'jobs/SUPERVISOR_PROGRESS.json',dict(stage='wait_current_guard_model_release',
                  snapshot_frozen=True,guard_worker_active=busy,gpu_mib=int(used[0]),updated_unix=time.time()))
            if time.monotonic()-started>1800:raise TimeoutError('current guard did not release GPU')
            time.sleep(10)
        try:
            run(['bash',ROOT/'worker.sh','local_20261113_01'],ROOT/'jobs/feature_supervisor.log',1800)
            assert (ROOT/'results/COMPLETE.json').exists()
        finally:
            # In the ordinary path all14 guards finished during snapshot
            # preparation. If interrupted, finish their recorded remainder.
            if not (GUARD/'jobs/COMPLETE.json').exists():
                run(['bash',AUDITS/'rescue_signal_recovery_20261113_v1/run_guards.sh','local_resume_after_live_20261113_01'],
                    ROOT/'jobs/guard_resume.log',11200)
            if not (SOURCE/'jobs/COMPLETE.json').exists():
                run([PYTHON,SOURCE/'launch_local.py','local_resume_after_live_20261113_01'],ROOT/'jobs/source_resume.log',120)
                write(ROOT/'jobs/SOURCE_RESUMED.json',read(SOURCE/'jobs/local_resume_after_live_20261113_01/LAUNCH.json'))
        write(ROOT/'jobs/COMPLETE.json',dict(status='current_snapshot_validated_rescue_resumed',
              validation_complete_sha256=sha(ROOT/'results/COMPLETE.json')))


if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(ROOT/'jobs/FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
