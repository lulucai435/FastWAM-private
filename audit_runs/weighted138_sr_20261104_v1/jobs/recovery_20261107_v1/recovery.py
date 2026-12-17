"""One inspected continuation of shard1; no retry loop or numerical changes."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = ROOT/'jobs/operations_20261105_v1'
spec = importlib.util.spec_from_file_location('_sealed_weighted_operations', PRIOR/'operations.py')
ops = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ops)
ops.OPS = HERE
ops.MAX_ATTEMPTS = 1
common, original = ops.common, ops.original


def workspace_jobs():
    plan = common.read(HERE/'shard1/attempt1/plan.json')
    raw = original.call(['acp','jobs','list','--workspace-name',plan['workspace'],'-o','json'])
    return [] if raw.strip() == 'No jobs found' else json.loads(raw)


ops.workspace_jobs = workspace_jobs


def submit():
    with (ROOT/'jobs/MONITOR.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ops.verify()
        common.verify()
        ops.preflight.check_complete()
        plan = common.read(HERE/'shard1/attempt1/plan.json')
        existing = original.matching(plan)
        if not existing:
            previous = json.loads(original.call(['acp','jobs','describe','pt-jpie1zbo',
                                                 '--workspace-name',plan['workspace']]))
            assert previous['state'] == 'FAILED', 'Do not revive a manually stopped or active job'
            common.write(HERE/'PREVIOUS_JOB_VERIFIED.json', previous)
            diagnosis = ops.failure_classification(PRIOR/'shard1/attempt3')
            assert diagnosis['retry_permitted'], diagnosis
            common.write(HERE/'PREVIOUS_FAILURE_REVIEW.json', diagnosis)
            ops.no_active_same_shard(1)
            completed, pending, _ = ops.completed_inventory(1)
            assert len(completed) == 18 and len(pending) == 22, (len(completed), len(pending))
            assert set(pending) == {('handover_block',8),('handover_block',9)} | {
                (task,i) for task in ('open_microwave','put_bottles_dustbin') for i in range(10)}
            (HERE/'create_help.txt').write_text(original.call(['acp','jobs','create','--help']))
        if not (HERE/'EPOCH.json').exists():
            common.write(HERE/'EPOCH.json',dict(started_utc=ops.now(),deadline_epoch=time.time()+43200,
                                             max_monitor_seconds=43200,max_new_jobs=1))
        status = ops.launch(1,1)
        print('SUBMITTED_SINGLE_CONTINUATION',json.dumps(status),flush=True)


def monitor():
    with (ROOT/'jobs/MONITOR.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ops.verify()
        deadline=common.read(HERE/'EPOCH.json')['deadline_epoch']
        common.write(HERE/'MONITOR_STARTED.json',dict(pid=os.getpid(),utc=ops.now(),deadline_epoch=deadline))
        while time.time()<deadline:
            status=ops.inspect(1,1)
            progress=dict(state=status['state'],job=status['job'],utc=ops.now(),pid=os.getpid(),
                          deadline_epoch=deadline,max_new_jobs=1,automatic_resubmission=False)
            common.write(HERE/'MONITOR.json',progress)
            if status['state']=='SUCCEEDED':
                ops.verify_inventory(HERE/'shard1/attempt1')
                completed,pending,_=ops.completed_inventory(1)
                assert len(completed)==40 and not pending
                subprocess.run([sys.executable,str(ROOT/'analyze.py'),'--final'],check=True,
                               timeout=max(1,deadline-time.time()))
                receipt=common.read(ROOT/'results/COMPLETE.json')
                assert receipt['complete'] and receipt['new_rollouts']==120
                for name,digest in receipt['files'].items():
                    assert common.sha(ROOT/'results'/name)==digest
                done=dict(progress,state='COMPLETE',complete=True,
                          results_receipt_sha256=common.sha(ROOT/'results/COMPLETE.json'))
                common.write(HERE/'COMPLETE.json',done)
                common.write(HERE/'MONITOR.json',done)
                common.write(ROOT/'jobs/MONITOR_COMPLETE.json',done)
                common.write(ROOT/'jobs/MONITOR.json',done)
                return
            if status['state'] in ('FAILED','STOPPED','CANCELLED','CANCELED','SUSPENDED'):
                halt=dict(progress,state='HALTED',cloud_state=status['state'],
                          reason='Single continuation ended without success; no further submission authorized for this controller')
                if status['state']=='FAILED':
                    halt['diagnosis']=ops.failure_classification(HERE/'shard1/attempt1')
                common.write(HERE/'MONITOR.json',halt)
                return
            time.sleep(min(45,max(0,deadline-time.time())))
        common.write(HERE/'MONITOR.json',dict(state='MONITOR_DEADLINE',utc=ops.now(),automatic_resubmission=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('submit','monitor','status','check','worker-start','worker-finish'))
    parser.add_argument('--exit-code',type=int,default=0)
    args=parser.parse_args()
    if args.mode=='submit': submit()
    elif args.mode=='status': print(json.dumps(ops.inspect(1,1)),flush=True)
    elif args.mode=='check': ops.verify();print('RECOVERY_MANIFEST_VERIFIED',flush=True)
    elif args.mode.startswith('worker-'):
        ops.worker_event(HERE/'shard1/attempt1','start' if args.mode=='worker-start' else 'finish',args.exit_code)
    else:
        try: monitor()
        except BlockingIOError:
            print('ANOTHER_MONITOR_OWNS_THE_RUN',flush=True);raise SystemExit(75)
        except BaseException as exc:
            common.write(HERE/'MONITOR.json',dict(state='HALTED',utc=ops.now(),error=repr(exc),
                traceback=traceback.format_exc(),automatic_resubmission=False))
            raise
