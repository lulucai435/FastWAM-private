"""One inspected recovery of the interrupted pilot, followed by gated release.

The frozen SR program, candidate, scenes and thresholds are unchanged. This
controller never stops cloud jobs or automatically retries a failed execution.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

RECOVERY = Path(__file__).resolve().parent
ROOT = RECOVERY.parents[2]
sys.path.insert(0, str(ROOT))
import run_common as common
import submit as original
from gpu_preflight import check_complete

BAD = {'FAILED', 'STOPPED', 'CANCELLED', 'CANCELED', 'SUSPENDED'}


def verify():
    for filename, expected in common.read(RECOVERY / 'MANIFEST.json')['files'].items():
        assert common.sha(filename) == expected, filename


def inspect():
    plan = common.read(RECOVERY / 'plan.json')
    jobs = original.matching(plan)
    assert len(jobs) == 1, 'Expected exactly one recovery job'
    job = jobs[0]['name']
    value = json.loads(
        original.call(['acp', 'jobs', 'describe', job, '--workspace-name', plan['workspace']]))
    assert len(value['roles']) == 1
    role = value['roles'][0]
    spec = role['resource_spec'][0]
    assert role['total_replicas'] == 1 and spec['name'] == plan['spec']
    assert role['startup_script'] == plan['command'] and role['image_path'] == plan['image']
    assert spec['requests']['cpu'] == '8' and spec['requests']['memory'] == '128'
    assert spec['requests']['nvidia.com/gpu'] == '1'
    assert value['resource_pool']['name'] == plan['pool'] and value['scheduling']['quota_type'] == 'SPOT'
    assert value['fault_tolerance']['backoff_limit'] == 0 and value['lme']['max_retries'] == 0
    fields = ('mount_path', 'subdir', 'type', 'id')
    expected = common.read(ROOT / 'jobs/RESOURCE_TEMPLATE.json')['mount']
    assert {tuple(m[k] for k in fields) for m in value['mount']} == {tuple(m[k] for k in fields) for m in expected}
    common.write(RECOVERY / 'job_verified.json', value)
    status = dict(shard=0, job=job, state=value['state'], resource_verified=True,
        observed_update_time=value.get('update_time'), previous_job='pt-2vt5mjih', recovery_directory=str(RECOVERY))
    common.write(RECOVERY / 'STATUS.json', status)
    current = common.read(ROOT / 'CURRENT_ATTEMPTS.json')
    current['jobs']['0'] = status
    current['complete'] = len(current['jobs']) == 3 and all(v['state'] == 'SUCCEEDED' for v in current['jobs'].values())
    common.write(ROOT / 'CURRENT_ATTEMPTS.json', current)
    return status


def submit_locked():
    verify()
    common.verify()
    plan = common.read(RECOVERY / 'plan.json')
    assert not (RECOVERY / 'CREATE_ATTEMPT.json').exists(), 'Reconcile previous attempt instead of duplicating'
    assert not original.matching(plan)
    old_plan = common.read(ROOT / 'jobs/0/plan.json')
    previous = original.matching(old_plan)
    assert len(previous) == 1 and previous[0]['name'] == 'pt-2vt5mjih'
    old = json.loads(original.call(['acp','jobs','describe','pt-2vt5mjih','--workspace-name',plan['workspace']]))
    assert old['state'] == 'FAILED', 'Original pilot must be terminal before recovery'
    for shard in (1, 2):
        assert not original.matching(common.read(ROOT / f'jobs/{shard}/plan.json')), 'Another shard already exists; reconcile first'
    assert not (ROOT / 'gpu_preflight/COMPLETE.json').exists()
    inventory = common.read(RECOVERY / 'INVENTORY.json')
    for filename, digest in inventory['archived_files'].items():
        assert common.sha(filename) == digest, filename
    assert not (ROOT / 'gpu_preflight/runs/adjust_bottle_0').exists(), 'Incomplete preflight must be archived first'
    args = ['acp','jobs','create','--workspace-name',plan['workspace'],'--aec2-name',plan['pool'],
        '--job-name',plan['name'],'--container-image-url',plan['image'],'--training-framework','pytorch',
        '--worker-spec',plan['spec'],'--worker-nodes','1','--priority','NORMAL','--quota-type','spot',
        '--enable-fault-tolerance=false','--retry-times','0','--storage-mount',plan['mounts'],
        '--env','NVIDIA_DRIVER_CAPABILITIES:all','--command',plan['command']]
    common.write(RECOVERY / 'CREATE_ATTEMPT.json', dict(args=args))
    (RECOVERY / 'create_response.txt').write_text(original.call(args))
    jobs = original.matching(plan)
    assert len(jobs) == 1, 'Ambiguous creation: no blind retry'
    common.write(RECOVERY / 'submission.json', jobs[0])
    print(inspect(), flush=True)


def submit_once():
    with (RECOVERY / 'SUBMIT.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        submit_locked()


def monitor():
    verify()
    started = time.monotonic()
    with (ROOT / 'jobs/MONITOR.lock').open('a') as global_lock, (RECOVERY / 'MONITOR.lock').open('a') as lock:
        fcntl.flock(global_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        released = False
        while time.monotonic() - started < 43200:
            pilot = inspect()
            assert pilot['state'] not in BAD, pilot
            if not released and (ROOT / 'gpu_preflight/COMPLETE.json').exists():
                check_complete()
                for shard in (1, 2):
                    plan = common.read(ROOT / f'jobs/{shard}/plan.json')
                    jobs = original.matching(plan)
                    assert len(jobs) <= 1
                    if not jobs:
                        original.main([shard], False)
                released = True
            if released:
                original.main((1, 2), True)
            else:
                assert pilot['state'] != 'SUCCEEDED', 'Pilot ended without a completed preflight'
            current = common.read(ROOT / 'CURRENT_ATTEMPTS.json')['jobs']
            assert not any(v['state'] in BAD for v in current.values()), current
            status = dict(pid=os.getpid(), state='RUNNING_ROLLOUTS' if released else 'WAITING_FOR_GPU_PREFLIGHT',
                jobs=current, released_shards=[0,1,2] if released else [0], automatic_gpu_retries=0,
                max_wait_seconds=43200, elapsed_seconds=round(time.monotonic()-started), recovery_directory=str(RECOVERY))
            common.write(RECOVERY / 'MONITOR.json', status)
            common.write(ROOT / 'jobs/MONITOR.json', status)
            print(status['state'], {k:v['state'] for k,v in current.items()}, flush=True)
            if released and len(current) == 3 and all(v['state'] == 'SUCCEEDED' for v in current.values()):
                remaining = max(1, 43200 - (time.monotonic() - started))
                subprocess.run([sys.executable, str(ROOT / 'analyze.py'), '--final'], check=True, timeout=remaining)
                receipt = common.read(ROOT / 'results/COMPLETE.json')
                assert receipt['complete']
                for name, digest in receipt['files'].items():
                    assert common.sha(ROOT / 'results' / name) == digest
                done = dict(status, state='COMPLETE', complete=True, results_receipt_sha256=common.sha(ROOT/'results/COMPLETE.json'))
                common.write(RECOVERY / 'MONITOR_COMPLETE.json', done)
                common.write(RECOVERY / 'MONITOR.json', done)
                common.write(ROOT / 'jobs/MONITOR_COMPLETE.json', done)
                common.write(ROOT / 'jobs/MONITOR.json', done)
                return
            time.sleep(45)
        raise TimeoutError('Recovery monitoring deadline; no GPU retry or job stop was performed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('submit','status','monitor','check'))
    mode = parser.parse_args().mode
    if mode == 'submit':
        submit_once()
    elif mode == 'status':
        print(inspect(), flush=True)
    elif mode == 'check':
        verify()
        print('RECOVERY_SOURCE_VERIFIED', flush=True)
    else:
        try:
            monitor()
        except BlockingIOError:
            print('ANOTHER_MONITOR_OWNS_THE_RUN; shared status unchanged', flush=True)
            raise SystemExit(75)
        except BaseException as error:
            status = dict(state='FAILED', pid=os.getpid(), error=repr(error), traceback=traceback.format_exc(), automatic_gpu_retries=0, recovery_directory=str(RECOVERY))
            common.write(RECOVERY / 'MONITOR.json', status)
            common.write(ROOT / 'jobs/MONITOR.json', status)
            raise
