"""Bounded release/completion monitor for exactly three authorized SR shards.

Never stops jobs or automatically retries GPU executions. Runs on the preparation
host with its existing SCO profile; workers need no cloud credentials.
"""
import fcntl
import os
import subprocess
import sys
import time
import traceback

import submit
from gpu_preflight import check_complete
from run_common import ROOT, read, write, sha

STATUS = ROOT / 'jobs/MONITOR.json'
BAD = {'FAILED', 'STOPPED', 'CANCELLED', 'CANCELED', 'SUSPENDED'}
MAX_WAIT_SECONDS = 12 * 3600


def main():
    started = time.monotonic()
    with (ROOT / 'jobs/MONITOR.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan0 = read(ROOT / 'jobs/0/plan.json')
        pilots = submit.matching(plan0)
        assert len(pilots) == 1, 'Pilot must already exist exactly once'
        pilot = pilots[0]['name']
        released = False
        while time.monotonic() - started < MAX_WAIT_SECONDS:
            if not released and (ROOT / 'gpu_preflight/COMPLETE.json').exists():
                check_complete()
                for shard in (1, 2):
                    plan = read(ROOT / f'jobs/{shard}/plan.json')
                    jobs = submit.matching(plan)
                    assert len(jobs) <= 1, 'Ambiguous job identity'
                    if jobs:
                        submit.inspect(shard, plan, jobs[0]['name'])
                    else:
                        # submit refuses any previous CREATE_ATTEMPT, including
                        # an ambiguous network failure: reconciliation is manual.
                        submit.main([shard], False)
                released = True
            shards = (0, 1, 2) if released else (0,)
            submit.main(shards, True)
            current = read(ROOT / 'CURRENT_ATTEMPTS.json')['jobs']
            observed = {str(i): current[str(i)] for i in shards}
            assert not any(v['state'] in BAD for v in observed.values()), observed
            if not released:
                assert observed['0']['state'] != 'SUCCEEDED', 'Pilot ended without preflight receipt'
            state = dict(pid=os.getpid(), state='RUNNING_ROLLOUTS' if released else 'WAITING_FOR_GPU_PREFLIGHT',
                pilot=pilot, released_shards=[0, 1, 2] if released else [0], jobs=observed,
                elapsed_seconds=round(time.monotonic() - started), max_wait_seconds=MAX_WAIT_SECONDS,
                automatic_gpu_retries=0, manifest_sha256=sha(ROOT / 'MANIFEST.json'))
            write(STATUS, state)
            print(state['state'], {k: v['state'] for k, v in observed.items()}, flush=True)
            if released and all(v['state'] == 'SUCCEEDED' for v in observed.values()):
                subprocess.run([sys.executable, str(ROOT / 'analyze.py'), '--final'], check=True)
                receipt = read(ROOT / 'results/COMPLETE.json')
                assert receipt['complete']
                for name, digest in receipt['files'].items():
                    assert sha(ROOT / 'results' / name) == digest, name
                write(ROOT / 'jobs/MONITOR_COMPLETE.json', dict(complete=True,
                    results_receipt_sha256=sha(ROOT / 'results/COMPLETE.json'), jobs=observed,
                    manifest_sha256=sha(ROOT / 'MANIFEST.json')))
                write(STATUS, dict(state, state='COMPLETE'))
                return
            time.sleep(45)
        raise TimeoutError('Bounded12h monitor ended; no GPU retry or job stop was performed')


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        write(STATUS, dict(state='FAILED', pid=os.getpid(), error=repr(error),
            traceback=traceback.format_exc(), automatic_gpu_retries=0))
        raise
