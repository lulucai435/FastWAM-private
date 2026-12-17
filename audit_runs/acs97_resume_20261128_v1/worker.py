"""Resume the two static ACS97 arms from their original task-level receipts."""
import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parent
PREFIX = ROOT.parent / 'acs50_10scenes_20261126_v1'
NO_PREFIX = ROOT.parent / 'acs50_noprefix_10scenes_20261126_v1'
CAMPAIGNS = {'prefix3': PREFIX, 'noprefix': NO_PREFIX}

sys.path.insert(0, str(PREFIX))
from common import read, sha, write


def case_ids(campaign, task):
    path = campaign / 'runs' / task / 'search' / 'episodes'
    return {int(p.stem) for p in path.glob('[0-9][0-9][0-9][0-9].json')}


def complete(campaign, task, digest):
    receipt = campaign / 'jobs' / task / 'COMPLETE.json'
    result = campaign / 'results' / f'{task}.json'
    if not receipt.is_file() or not result.is_file():
        return False
    record = read(receipt)
    return (record['task'] == task and record['status'] == 'complete' and record['rollouts'] == 20
            and record['manifest_sha256'] == digest and record['result_sha256'] == sha(result)
            and case_ids(campaign, task) == set(range(20)))


def scenes_ready(task):
    return all((PREFIX / 'pairs' / task / f'{i:04d}.json').is_file() for i in range(10))


def run(study, shard):
    if study in ('both', 'noprefix') and shard not in (0, 1):
        raise ValueError('No-prefix backfill is restricted to the two failed shards 0 and 1')
    stages = tuple(CAMPAIGNS) if study == 'both' else (study,)
    roots = [CAMPAIGNS[s] for s in stages]
    design = read(PREFIX / 'PROTOCOL.json')
    tasks = design['tasks'][shard::4]
    for campaign in roots:
        protocol = read(campaign / 'PROTOCOL.json')
        assert protocol['tasks'] == design['tasks'] and len(set(protocol['tasks'])) == 50
        assert protocol['arms'] == ['shared50', 'task97'] and protocol['scenes_per_task'] == 10
    digests = {s: sha(CAMPAIGNS[s] / 'MANIFEST.json') for s in stages}

    # Resolve the two previously blocked tasks early, after one ordinary task.
    priority = {0: 'click_alarmclock', 1: 'press_stapler'}.get(shard)
    if priority in tasks:
        tasks.remove(priority)
        tasks.insert(1, priority)
    if shard == 2:
        # The still-running no-prefix S2 creates exactly these same initial scenes.
        tasks.sort(key=lambda task: not scenes_ready(task))

    label = f's{shard}'
    out = ROOT / 'workers' / study / label
    out.mkdir(parents=True, exist_ok=True)
    attempt = datetime.now(timezone.utc).strftime('resume_%Y%m%dT%H%M%S_') + uuid.uuid4().hex[:8]
    env = dict(os.environ, NVIDIA_DRIVER_CAPABILITIES='all', CUDA_VISIBLE_DEVICES='0')
    env['LD_LIBRARY_PATH'] = '/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:' + env.get('LD_LIBRARY_PATH', '')
    errors, held = [], []
    with (out / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        logs = out / attempt
        logs.mkdir()

        def status(phase, **fields):
            row = dict(phase=phase, study=study, shard=label, attempt=attempt, tasks=tasks,
                       updated=datetime.now(timezone.utc).isoformat(), manifest_sha256=digests,
                       held=held, errors=errors, **fields)
            write(out / 'WORKER_STATUS.json', row)
            print(row, flush=True)

        status('preflight')
        inv = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,uuid,memory.total,driver_version',
                                       '--format=csv'], env=env, text=True)
        (logs / 'gpu.csv').write_text(inv)
        for task in tasks:
            for stage in stages:
                campaign = CAMPAIGNS[stage]
                if complete(campaign, task, digests[stage]):
                    continue
                if (shard == 2 or stage == 'noprefix') and not scenes_ready(task):
                    # One producer per scene. Other eligible tasks still run.
                    errors.append(dict(stage=stage, task=task, reason='awaiting canonical scene admission'))
                    continue
                before = case_ids(campaign, task)
                log = logs / f'{stage}_{task}.log'
                partial_press = stage == 'noprefix' and task == 'press_stapler'
                if partial_press:
                    command = ['bash', str(ROOT / 'press_resume.sh'), label, attempt]
                else:
                    command = ['bash', str(campaign / 'run_task.sh'), task, label, attempt]
                status('running', task=task, stage=stage, log=str(log), already_scored=len(before))
                with log.open('xb') as stream:
                    code = subprocess.run(command, cwd=campaign, env=env,
                                          stdout=stream, stderr=subprocess.STDOUT).returncode
                after = case_ids(campaign, task)
                assert before <= after, (stage, task, 'Previously scored episode disappeared')
                if partial_press and code in (0, 3):
                    summary = ROOT / 'press_runs' / attempt / 'SUMMARY.json'
                    if summary.is_file() and (code == 3 or set(range(20)) - after == {4, 5}):
                        held.append(dict(stage=stage, task=task, pending=sorted(set(range(20)) - after),
                                         reason='original numerical gate', summary=str(summary)))
                        continue
                if code or not complete(campaign, task, digests[stage]):
                    errors.append(dict(stage=stage, task=task, rc=code,
                                       completed=len(after), log=str(log)))
        phase = 'partial' if errors else ('complete_except_held' if held else 'complete')
        status(phase)
        return int(bool(errors))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', required=True, choices=('prefix3', 'noprefix', 'both'))
    parser.add_argument('--shard', required=True, choices=range(4), type=int)
    args = parser.parse_args()
    raise SystemExit(run(args.study, args.shard))
