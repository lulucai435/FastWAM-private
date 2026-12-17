"""Release the three remaining finite shards only after real GPU evidence passes.

This bounded controller never stops jobs or retries a failed GPU experiment.
It uses the already configured named SCO profile on the preparation machine.
"""
import fcntl
import json
import time
import traceback
import submit
from run_common import ROOT, read, write, sha
from gpu_preflight import check_complete

STATUS = ROOT / 'jobs/CONTROLLER.json'
TERMINAL_BAD = {'FAILED', 'STOPPED', 'CANCELLED', 'CANCELED', 'SUSPENDED', 'SUCCEEDED'}


def main():
    started = time.monotonic()
    deadline = started + 24 * 3600
    with (ROOT/'jobs/CONTROLLER.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan0 = read(ROOT/'jobs/0/plan.json')
        jobs = submit.matching(plan0)
        assert len(jobs) == 1, 'Pilot must already be submitted exactly once'
        pilot = jobs[0]['name']
        while time.monotonic() < deadline:
            if (ROOT/'gpu_preflight/COMPLETE.json').exists():
                receipt = check_complete()
                missing = []
                for shard in (1, 2, 3):
                    plan = read(ROOT/f'jobs/{shard}/plan.json')
                    matched = submit.matching(plan)
                    assert len(matched) <= 1
                    if matched:
                        submit.inspect(shard, plan, matched[0]['name'])
                    else:
                        missing.append(shard)
                if missing:
                    submit.main(missing, False)
                submit.main(range(4), True)
                write(STATUS, dict(state='RELEASED', pilot=pilot,
                    elapsed_seconds=round(time.monotonic()-started),
                    manifest_sha256=sha(ROOT/'MANIFEST.json'),
                    gpu_preflight_sha256=sha(ROOT/'gpu_preflight/COMPLETE.json'),
                    released_shards=[1,2,3], automatic_gpu_retries=0))
                print('PREFLIGHT_PASSED_REMAINING_SHARDS_RELEASED', flush=True)
                return
            current = submit.inspect(0, plan0, pilot)
            assert current['state'] not in TERMINAL_BAD, 'Pilot ended without complete real GPU preflight'
            write(STATUS, dict(state='WAITING_FOR_GPU_PREFLIGHT', pilot=pilot,
                pilot_state=current['state'], elapsed_seconds=round(time.monotonic()-started),
                max_wait_seconds=24*3600, automatic_gpu_retries=0))
            print('WAITING_FOR_GPU_PREFLIGHT', pilot, current['state'], flush=True)
            time.sleep(60)
        raise TimeoutError('GPU preflight did not complete within bounded24h controller window')


if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        write(STATUS, dict(state='FAILED', error=repr(error), traceback=traceback.format_exc(),
                          automatic_gpu_retries=0))
        raise
