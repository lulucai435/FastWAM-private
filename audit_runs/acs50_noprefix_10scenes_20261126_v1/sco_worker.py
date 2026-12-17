"""Run one of four disjoint task shards in the paired no-prefix experiment."""
import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import subprocess
import uuid

from common import ROOT, protocol, read, sha, write

SHARDS = 4


def run(shard):
    label = f's{shard}'
    out = ROOT / 'sco_jobs' / label
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tasks = protocol()['tasks'][shard::SHARDS]
        attempt = datetime.now(timezone.utc).strftime('sco_%Y%m%dT%H%M%S_') + uuid.uuid4().hex[:8]
        logs = out / attempt
        logs.mkdir()
        env = dict(os.environ, NVIDIA_DRIVER_CAPABILITIES='all', CUDA_VISIBLE_DEVICES='0')
        env['LD_LIBRARY_PATH'] = '/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:' + env.get('LD_LIBRARY_PATH', '')

        def status(phase, **fields):
            row = dict(shard=label, attempt=attempt, updated=datetime.now(timezone.utc).isoformat(),
                       phase=phase, tasks=tasks, **fields)
            write(out / 'WORKER_STATUS.json', row)
            print(row, flush=True)

        status('preflight')
        inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,uuid,memory.total,driver_version',
                                            '--format=csv'], text=True, env=env)
        (logs / 'gpu.csv').write_text(inventory)
        failures = []
        for task in tasks:
            complete = ROOT / 'jobs' / task / 'COMPLETE.json'
            result = ROOT / 'results' / f'{task}.json'
            if complete.is_file() and result.is_file():
                record = read(complete)
                if (record['rollouts'] == 20 and record['manifest_sha256'] == sha(ROOT / 'MANIFEST.json')
                        and record['result_sha256'] == sha(result)):
                    continue
            log = logs / f'{task}.log'
            status('running', task=task, log=str(log))
            with log.open('xb') as stream:
                proc = subprocess.run(['bash', str(ROOT / 'run_task.sh'), task, label, attempt],
                                      env=env, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            if proc.returncode or not complete.is_file():
                failures.append(dict(task=task, rc=proc.returncode, log=str(log)))
        status('partial' if failures else 'complete', failures=failures)
        return 1 if failures else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('shard', type=int, choices=range(SHARDS))
    raise SystemExit(run(parser.parse_args().shard))
