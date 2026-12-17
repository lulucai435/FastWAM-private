"""Run a disjoint task shard, with each comparison on the same ten admitted scenes."""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess
import uuid

ROOT = Path(__file__).resolve().parent
ACS = ROOT.parent / 'acs50_10scenes_20261126_v1'
BAC = ROOT.parent / 'bac50_10scenes_20261126_v1'
DYNAMIC = ROOT.parent / 'dynamic50_10scenes_20261126_v1'
TOTAL_SHARDS = 4


def write(path, record):
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
    os.replace(temp, path)


def stages(task, shard, attempt, scope):
    if scope == 'dynamic':
        yield 'admit', [ACS/'run_task.sh', task, shard, attempt, '--admit-only']
    if scope in ('static', 'both'):
        yield 'acs97', [ACS/'run_task.sh', task, shard, attempt]
        yield 'full300', [BAC/'worker.sh', 'full300', task]
        yield 'bac75', [BAC/'worker.sh', 'bac75', task]
    if scope in ('dynamic', 'both'):
        yield 'dynamic', [DYNAMIC/'worker.sh', task, attempt]


def run(scope, shard_index):
    tasks = json.loads((ACS/'PROTOCOL.json').read_text())['tasks']
    assert len(tasks) == 50 and len(set(tasks)) == 50
    shard = f's{shard_index}'
    batch = tasks[shard_index::TOTAL_SHARDS]
    out = ROOT/'jobs'/scope/shard
    out.mkdir(parents=True, exist_ok=True)
    attempt = dt.datetime.now(dt.timezone.utc).strftime('sco_%Y%m%dT%H%M%S_') + uuid.uuid4().hex[:8]
    with (out/'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        logdir = out/attempt
        logdir.mkdir()
        def status(phase, **fields):
            row = dict(phase=phase, scope=scope, shard=shard, attempt=attempt,
                       updated=dt.datetime.now(dt.timezone.utc).isoformat(), **fields)
            write(out/'WORKER_STATUS.json', row)
            print(json.dumps(row), flush=True)
        failed = []
        env = dict(os.environ, NVIDIA_DRIVER_CAPABILITIES='all', SR_SHARD=shard, CUDA_VISIBLE_DEVICES='0')
        env['LD_LIBRARY_PATH'] = '/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:' + env.get('LD_LIBRARY_PATH', '')
        status('preflight', tasks=batch)
        inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,uuid,memory.total,driver_version',
                         '--format=csv'], text=True, env=env)
        (logdir/'gpu.csv').write_text(inventory)
        print(inventory,flush=True)
        (out/'finished').mkdir(exist_ok=True)
        for task in batch:
            for stage, command in stages(task, shard, attempt, scope):
                marker = out/'finished'/f'{task}_{stage}.json'
                if marker.exists():
                    continue
                log = logdir/f'{task}_{stage}.log'
                status('running', task=task, stage=stage, log=str(log))
                with log.open('xb') as stream:
                    rc = subprocess.run(['bash', *map(str, command)], cwd=ROOT, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT).returncode
                if rc:
                    failed.append(dict(task=task,stage=stage,rc=rc,log=str(log)))
                    if stage in ('acs97','admit'):
                        # BAC and native need all ten scenes from the ACS producer.
                        break
                else:
                    write(marker,dict(task=task,stage=stage,attempt=attempt,log=str(log)))
        status('partial' if failed else 'complete', errors=failed, tasks=batch)
        return 1 if failed else 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('scope', choices=['static','dynamic','both'])
    ap.add_argument('shard', type=int, choices=range(TOTAL_SHARDS))
    args=ap.parse_args()
    raise SystemExit(run(args.scope,args.shard))
