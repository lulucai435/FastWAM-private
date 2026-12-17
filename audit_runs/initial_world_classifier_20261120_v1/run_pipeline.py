"""Collect initial observations, learn a classifier, then resume failure-only tests."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import traceback
from world_io import read, write

ROOT = Path(__file__).resolve().parent
PYTHON = '/data/code/FastWAM/.venv/bin/python'


def stage(name, command, cwd=None):
    log = ROOT / 'jobs' / (name + '.log')
    write(ROOT / 'jobs/PIPELINE_PROGRESS.json', dict(phase=name, status='running', log=str(log)))
    with log.open('a') as stream:
        child = subprocess.Popen(command, cwd=cwd or ROOT, stdout=stream, stderr=subprocess.STDOUT)
        code = child.wait()
    assert code == 0, (name, code, str(log))
    print('PIPELINE_STAGE_COMPLETE', name, flush=True)


def main():
    (ROOT / 'jobs').mkdir(exist_ok=True)
    with (ROOT / 'jobs/pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        used = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'], text=True).splitlines()
        assert len(used) == 1 and int(used[0]) < 600, used
        env = str(ROOT / 'runtime_env.sh')
        stage('initial_inputs', ['bash', env, str(ROOT / 'collect_initial_inputs.py')], ROOT / 'robotwin_root')
        stage('freeze_inputs', [PYTHON, '-B', str(ROOT / 'finalize_inputs.py')])
        stage('world_features', ['bash', env, str(ROOT / 'collect_world.py')])
        stage('classifier', [PYTHON, '-B', str(ROOT / 'fit_classifier.py')])
        write(ROOT / 'jobs/CLASSIFIER_PIPELINE_COMPLETE.json', dict(status='complete',
            world_complete=read(ROOT / 'jobs/WORLD_COMPLETE.json'), original_success_guards_run=0))
        # Keep the remaining five failed-scene tests alive as requested, with no102 guards.
        old = ROOT.parent / 'first_plan_full120_20261120_v1'
        remaining = ROOT.parent / 'first_plan_classifier_20261120_v1/remaining_failures_runner.py'
        with (old / 'jobs/worker.lock').open('a') as old_lock:
            fcntl.flock(old_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.environ['ROLLOUT_ATTEMPT'] = 'local_after_initial_world_20261120_01'
            stage('remaining_failures', ['bash', str(old / 'runtime_env.sh'), str(remaining)])
        write(ROOT / 'jobs/PIPELINE_COMPLETE.json', dict(status='complete', success_guards_cancelled=102))


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        write(ROOT / 'jobs/PIPELINE_FAILURE.json', dict(error=repr(error), traceback=traceback.format_exc()))
        raise
