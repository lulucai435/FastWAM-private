"""User-authorized OR race for exactly two existing ACP jobs; never submits jobs."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
SCO = '/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco'
JOBS = ('pt-msd9pe8b', 'pt-jitgzu6u')
BASE = '/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1'
EXPECTED = {
    JOBS[0]: ('computing-cluster-01e', f'{BASE}/worker.sh a1'),
    JOBS[1]: ('computing-cluster-01e-02', f'{BASE}/worker_unique.sh recovery_20261020'),
}
TERMINAL = {'FAILED', 'SUCCEEDED', 'SUSPENDED', 'STOPPED', 'CANCELLED', 'CANCELED', 'DELETED'}


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(name, value):
    target = ROOT / name
    temp = target.with_suffix(target.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    os.replace(temp, target)


def event(kind, **fields):
    row = dict(time=stamp(), event=kind, **fields)
    with (ROOT / 'events.jsonl').open('a') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(row, ensure_ascii=False), flush=True)


def call(action, job, json_output=False):
    assert job in JOBS
    command = [SCO, '--profile', 'loop', 'acp', 'jobs', action, job,
               '--workspace-name', 'share-space-01e']
    if json_output:
        command += ['-o', 'json']
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError(f'{action} {job}: {result.returncode}: {result.stderr[-1500:]}')
    return json.loads(result.stdout) if json_output else result.stdout


def assigned_workers(output):
    """Parse the installed CLI's wrapped table; Pending without HOST_IP is not assigned."""
    assigned = []
    for line in output.splitlines():
        cells = [c.strip() for c in line.split('|')]
        if len(cells) == 7 and cells[1].startswith('pt-'):
            if cells[3] and cells[5] in {'Pending', 'Running'}:
                assigned.append(dict(worker=cells[1], host=cells[3], pod=cells[4], phase=cells[5]))
    return assigned


def describe(job):
    value = call('describe', job, True)
    pool, suffix = EXPECTED[job]
    assert value['name'] == job and value['workspace_name'] == 'share-space-01e'
    assert value['ownership']['user_name'] == 'L202500128'
    assert value['resource_pool']['name'] == pool
    assert value['roles'][0]['startup_script'] == f'timeout --signal=TERM --kill-after=60s 10800 bash {suffix}'
    return dict(job=job, state=value['state'], start_time=value.get('start_time'),
                pool=pool, assigned=[])


def snapshot():
    result = {}
    for job in JOBS:
        row = describe(job)
        if row['state'] in {'STARTING', 'RUNNING'}:
            row['assigned'] = assigned_workers(call('get-workers', job))
        result[job] = row
    return result


def eligible(row):
    return row['state'] == 'SUCCEEDED' or (
        row['state'] in {'STARTING', 'RUNNING'} and bool(row['assigned']))


def pick(rows, first_seen):
    candidates = [j for j in JOBS if eligible(rows[j])]
    def key(job):
        row = rows[job]
        started = row['start_time']
        when = datetime.datetime.fromisoformat(started.replace('Z', '+00:00')).timestamp() if started else first_seen[job]
        # Completed work wins; otherwise earliest observed/platform allocation.
        return (row['state'] != 'SUCCEEDED', when, JOBS.index(job))
    return min(candidates, key=key) if candidates else None


def commit_choice(rows, first_seen, get_snapshot=snapshot):
    winner = pick(rows, first_seen)
    if winner is None:
        return None
    # Recheck immediately before committing; a failed winner must not kill the backup.
    fresh = get_snapshot()
    if not eligible(fresh[winner]):
        return None
    loser = next(j for j in JOBS if j != winner)
    return dict(winner=winner, loser=loser, selected_at=stamp(), evidence=fresh)


def main():
    lock = (ROOT / 'watch.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (ROOT / 'DONE.json').exists():
        return
    decision = json.loads((ROOT / 'decision.json').read_text()) if (ROOT / 'decision.json').exists() else None
    first_seen = {}
    deadline = time.monotonic() + 7 * 24 * 3600
    save('process.json', dict(pid=os.getpid(), started_at=stamp(), jobs=JOBS,
        interval_seconds=15, maximum_days=7, authorization='一个排上了，另一个就取消'))
    event('watch_started', pid=os.getpid())
    while time.monotonic() < deadline:
        try:
            rows = snapshot()
            now = time.time()
            for job, row in rows.items():
                if eligible(row):
                    first_seen.setdefault(job, now)
            save('status.json', dict(checked_at=stamp(), jobs=rows, decision=decision))
            if decision is None:
                if all(row['state'] in TERMINAL for row in rows.values()):
                    save('DONE.json', dict(time=stamp(), reason='both_already_terminal', jobs=rows))
                    return
                decision = commit_choice(rows, first_seen)
                if decision:
                    save('decision.json', decision)
                    event('winner_selected', winner=decision['winner'], loser=decision['loser'])
            if decision:
                # The choice is latched before any stop request; never switch sides.
                loser = decision['loser']
                row = describe(loser)
                if row['state'] in TERMINAL:
                    save('DONE.json', dict(time=stamp(), decision=decision, loser_state=row['state']))
                    event('completed', winner=decision['winner'], loser=loser, loser_state=row['state'])
                    return
                if row['state'] not in {'SUSPENDING', 'STOPPING', 'CANCELLING', 'CANCELING'}:
                    # If the winner vanished before the first request, keep the backup.
                    if not (ROOT / 'stop_requested.json').exists():
                        winner_now = describe(decision['winner'])
                        if winner_now['state'] in TERMINAL and winner_now['state'] != 'SUCCEEDED':
                            save('DONE.json', dict(time=stamp(), reason='winner_failed_before_stop_backup_preserved', decision=decision))
                            return
                    event('stop_request', job=loser)
                    response = call('stop', loser)
                    save('stop_requested.json', dict(time=stamp(), job=loser, response=response))
                    event('stop_accepted', job=loser, response=response.strip())
        except Exception as exc:
            event('poll_error', error=repr(exc))
        time.sleep(15)
    save('EXPIRED.json', dict(time=stamp(), reason='seven_day_monitor_limit', decision=decision))


if __name__ == '__main__':
    main()
