"""Keep the current task alive, then resume only the authorized failure cohort."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT.parent / 'first_plan_full120_20261120_v1'
JOBS = ROOT / 'jobs'


def write(name, data):
    JOBS.mkdir(exist_ok=True)
    path = JOBS / name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def cmdline(pid):
    try:
        return (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
    except FileNotFoundError:
        return []


def alive(pid):
    try:
        stat = (Path('/proc') / str(pid) / 'stat').read_text()
        return stat.split(') ', 1)[1].split()[0] not in ('Z', 'X')
    except FileNotFoundError:
        return False


def main(pid):
    JOBS.mkdir(exist_ok=True)
    with (JOBS / 'takeover.lock').open('w') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert str(EXPERIMENT / 'runner.py').encode() in cmdline(pid)
        progress = json.loads((EXPERIMENT / 'jobs/PROGRESS.json').read_text())
        assert progress['phase'] == 'remaining_failures'
        os.kill(pid, signal.SIGSTOP)
        children = [int(x) for x in (Path('/proc') / str(pid) / 'task' / str(pid) / 'children').read_text().split()]
        children = [c for c in children if b'script/eval_policy.py' in cmdline(c)]
        assert len(children) <= 1
        record = dict(reason='User clarified: classify initial states; cancel all102 success-guard rollouts',
                      cancelled_phase='success_guards', cancelled_rollouts=102,
                      preserved_running_children=children, suspended_scheduler_pid=pid,
                      continuation=str(ROOT / 'remaining_failures_runner.py'),
                      continuation_sha256=hashlib.sha256((ROOT / 'remaining_failures_runner.py').read_bytes()).hexdigest(),
                      status='current_task_continues; full120 scheduler suspended')
        write('RESCOPE.json', record)
        (EXPERIMENT / 'jobs/USER_RESCOPE.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
        print('SUCCESS_GUARDS_CANCELLED; CURRENT_TASK_CONTINUES', children, flush=True)
        # The old scheduler cannot advance, but its independent rollout process can finish.
        while any(alive(c) for c in children):
            time.sleep(1)
        if alive(pid):
            os.kill(pid, signal.SIGTERM)
            os.kill(pid, signal.SIGCONT)
        while alive(pid):
            time.sleep(.2)
        with (EXPERIMENT / 'jobs/worker.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            env = dict(os.environ, ROLLOUT_ATTEMPT='local_20261120_failures_only_01')
            record['status'] = 'running_remaining_failures_only'
            write('RESCOPE.json', record)
            code = subprocess.call(['bash', str(EXPERIMENT / 'runtime_env.sh'),
                                    str(ROOT / 'remaining_failures_runner.py')], env=env)
            write('EXIT.json', dict(code=code, success_guards_cancelled=True))
            assert code == 0
        print('FAILURE_COLLECTION_FINISHED; NO_SUCCESS_GUARDS_RUN', flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]))
