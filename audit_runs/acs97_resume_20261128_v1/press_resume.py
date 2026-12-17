"""Schedule remaining press_stapler scenes using the frozen no-prefix evaluator."""
import argparse
import linecache
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

import common
from common import canonical_pair, load_episode, pair_path, read, sha, verify, write
from native_recovery import camera_setup_crashed

HERE = Path(__file__).resolve().parent
TASK = 'press_stapler'
TARGET = tuple(range(3, 10))
ROOT = HERE.parent / 'acs50_noprefix_10scenes_20261126_v1'
CONFIG = ROOT / 'runs/press_stapler/search/config.json'
DIAGNOSTIC = ROOT / 'recovery/press/attempts/20261127T075632Z_b08a0f8e/diagnostic.json'
GATE_EXIT = 74


class SelectedCasesFinished(Exception):
    """The requested subset completed before the native full-task tally."""


def verify_study():
    assert ROOT == common.ROOT and os.environ['SR_TASK'] == TASK
    verify()
    assert sha(CONFIG) == '97e80477cbafbdab541873d66276a3cc6be6218b668a965ae33abb52ec1ef655'
    assert sha(DIAGNOSTIC) == 'f3fc6ebaf4f6e4a68ef3a3e3b70b004d47d3e9925b3a447e7ba7f6a28cb8d6c6'
    report = read(DIAGNOSTIC)
    assert not report['scored_episode'] and not report['original_warmup']['passed']
    assert report['scene_id'] == 2 and report['original_warmup']['arm'] == 'task97'
    assert report['pair_sha256'] == sha(pair_path(TASK, 4))
    for scene in range(10):
        assert canonical_pair(TASK, 2 * scene)['episode_id'] == scene
    for index in range(4):
        assert load_episode(TASK, 'search', index) is not None


def pending(blocked):
    return [scene for scene in TARGET if scene not in blocked and
            any(load_episode(TASK, 'search', 2 * scene + arm) is None for arm in (0, 1))]


def evaluate(scenes, logdir):
    from budget_router import Router

    def selected(scene_count):
        assert scene_count == 10
        for scene in scenes:
            yield 2 * scene
            yield 2 * scene + 1
        # The evaluator writes a separate full-task SR at normal return. The
        # sealed record_episode has already saved and aggregated genuine runs.
        raise SelectedCasesFinished

    common.execution_order = selected
    native = ROOT / 'robotwin_root'
    entry = native / 'script/eval_policy.py'
    os.chdir(native)
    sys.path.insert(0, str(entry.parent))
    sys.argv = [str(entry), '--config', str(CONFIG)]
    try:
        runpy.run_path(str(entry), run_name='__main__')
    except SelectedCasesFinished:
        assert not pending(set(TARGET) - set(scenes))
        return 0
    except AssertionError as error:
        # Only the documented numerical gate is safe to report as unscored
        # and move on. Other assertions or exceptions require investigation.
        trace = error.__traceback__
        while trace.tb_next:
            trace = trace.tb_next
        frame = trace.tb_frame
        if (frame.f_code is not Router.warm.__code__ or
                linecache.getline(frame.f_code.co_filename, trace.tb_lineno).strip()
                != 'assert rmse <= .02 and peak <= .25'):
            raise
        local = frame.f_locals
        case = local['self'].case
        scene = case['scene_id']
        assert scene in scenes and case['task'] == TASK
        assert load_episode(TASK, 'search', case['case_id']) is None
        record = dict(case=case, checked_mask=local['arm'],
                      canonical_pair_sha256=sha(pair_path(TASK, case['case_id'])),
                      manifest_sha256=sha(ROOT / 'MANIFEST.json'), episode_scored=False)
        for key in ('rmse', 'peak'):
            metric = float(local[key])
            record[key] = metric if math.isfinite(metric) else str(metric)
        write(logdir / 'unscored_gate.json', record)
        print('NUMERICAL_GATE_FAILED', record, flush=True)
        return GATE_EXIT
    raise RuntimeError('The native evaluator exited before finishing the requested subset')


def run(out):
    from analyze import analyze

    skipped = {}
    remaining = pending(skipped)
    deadline = time.monotonic() + common.protocol()['task_method_timeout_seconds']
    while remaining:
        for trial in ('primary', 'camera_retry'):
            logdir = out / f'scene{remaining[0]}_{trial}'
            logdir.mkdir(parents=True, exist_ok=False)
            log = logdir / 'worker.log'
            cmd = [sys.executable, '-B', '-u', str(Path(__file__).resolve()),
                   '--child', ','.join(map(str, remaining)), '--logdir', str(logdir)]
            with log.open('xb') as stream:
                rc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                    timeout=max(1, deadline - time.monotonic())).returncode
            if trial == 'primary' and camera_setup_crashed(rc, log, 0):
                print('RETRY_CAMERA_SETUP_SAME_SCENE', log, flush=True)
                continue
            break
        if rc == GATE_EXIT:
            record = read(logdir / 'unscored_gate.json')
            scene = record['case']['scene_id']
            assert scene in remaining
            skipped[scene] = str(logdir / 'unscored_gate.json')
        elif rc:
            raise RuntimeError(f'Native evaluator exited {rc}. See {log}')
        remaining = pending(skipped)
        if rc == 0:
            assert not remaining
    analyze(TASK)
    completed = [case_id for case_id in range(20)
                 if load_episode(TASK, 'search', case_id) is not None]
    write(out / 'SUMMARY.json', dict(task=TASK, diagnostic=str(DIAGNOSTIC),
          completed_case_ids=completed, target_case_ids=list(range(6, 20)),
          manifest_sha256=sha(ROOT / 'MANIFEST.json'), additional_unscored_gates=skipped,
          missing_case_ids=sorted(set(range(20)) - set(completed))))
    return 3 if skipped else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--child')
    parser.add_argument('--logdir', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    verify_study()
    if args.check:
        print('MISSING_ELIGIBLE_SCENES', pending({}))
    elif args.child:
        subset = list(map(int, args.child.split(',')))
        assert sorted(set(subset)) == subset and set(subset) <= set(TARGET)
        raise SystemExit(evaluate(subset, args.logdir))
    else:
        raise SystemExit(run(HERE / 'press_runs' / os.environ['ROLLOUT_ATTEMPT']))
