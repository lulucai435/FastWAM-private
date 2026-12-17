"""Resume four missing dustbin Global60 episodes with the unchanged old runtime."""
import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

NEW_ROOT = Path(__file__).resolve().parent
GLOBAL60 = NEW_ROOT.parent / 'global60_rollout_20261028_v1'
CANONICAL = NEW_ROOT.parent / 'global_dynamic_rollout_20261026_v1'
# Override the new script-directory precedence before loading any old module.
sys.path.insert(0, str(GLOBAL60))
import run_common as legacy

TASK = 'put_bottles_dustbin'
METHOD = 'global60_cg'
JOB = NEW_ROOT / 'jobs/global60_baseline'
PRESERVED_PREFIX = 16


def verify_new_manifest():
    visited, pins = set(), {}

    def visit(path):
        path = Path(path).resolve()
        if path in visited:
            return
        visited.add(path)
        manifest = legacy.read(path)
        for filename, digest in manifest['files'].items():
            file = Path(filename)
            if not file.is_absolute():
                file = path.parent / file
            key = str(file.resolve())
            assert key not in pins or pins[key] == digest, key
            pins[key] = digest
        for dependency in manifest.get('dependency_manifests', []):
            dependency = Path(dependency)
            visit(dependency if dependency.is_absolute() else path.parent / dependency)

    visit(NEW_ROOT / 'MANIFEST.json')
    # Require the recovery launch to remain tied to the original sealed sources.
    required = [GLOBAL60 / 'MANIFEST.json', GLOBAL60 / 'run_common.py',
                GLOBAL60 / 'sr_adapter.py', GLOBAL60 / 'robotwin_root/script/eval_policy.py',
                CANONICAL / 'MANIFEST.json', CANONICAL / 'recovery_v2/MANIFEST.json',
                CANONICAL / 'recovery_v3/MANIFEST.json']
    for path in required:
        assert str(path.resolve()) in pins, f'Original dependency is not pinned: {path}'
    # Merge all old dependencies and check overlapping pins before hashing once.
    visit(GLOBAL60 / 'MANIFEST.json')
    for filename, digest in pins.items():
        assert legacy.sha(filename) == digest, filename
    assert Path(legacy.__file__).resolve() == (GLOBAL60 / 'run_common.py').resolve()
    for name in ('sr_adapter', 'scene_state'):
        spec = importlib.util.find_spec(name)
        assert spec is not None and Path(spec.origin).resolve() == (GLOBAL60 / f'{name}.py').resolve()
    print('GLOBAL60_MANIFESTS_VERIFIED', len(pins), flush=True)


def canonical_pairs(n):
    pins = {}
    for index in range(n):
        # Original implementation verifies the parent, v2/v3 amendment chain.
        legacy.canonical_pair(TASK, index)
        path = legacy.pair_path(TASK, index)
        assert path == CANONICAL / 'pairs' / TASK / f'{index:04d}.json'
        pins[str(path)] = legacy.sha(path)
    return pins


def verified_rows(n):
    rows = [legacy.load_episode(TASK, METHOD, index) for index in range(n)]
    for row in rows:
        if row is None:
            continue
        assert (row['H'], row['N'], row['replan_steps']) == (32, 10, 8)
        assert (row['condition'], row['instruction_type']) == ('demo_clean', 'unseen')
        assert all(plan['budget'] == 60 and plan['layer_calls'] == 138 for plan in row['plans'])
    assert all(rows[:PRESERVED_PREFIX]), 'The existing first16 episodes must remain intact'
    return rows


def cleanup_process_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def main(preflight_only=False):
    verify_new_manifest()
    protocol = legacy.read(GLOBAL60 / 'PROTOCOL.json')
    n = protocol['episodes_per_task_method']
    assert n == 20 and legacy.METHODS == (METHOD,)
    JOB.mkdir(parents=True, exist_ok=True)
    with (JOB / 'RUN.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pairs = canonical_pairs(n)
        previous = verified_rows(n)
        missing = [i for i, row in enumerate(previous) if row is None]
        assert set(missing).issubset(range(PRESERVED_PREFIX, n))
        preserved = {str(legacy.episode_path(TASK, METHOD, i)): legacy.sha(legacy.episode_path(TASK, METHOD, i))
                     for i, row in enumerate(previous) if row is not None}
        attempt = os.environ.get('ROLLOUT_ATTEMPT', f'preflight-{os.getpid()}')
        identity = dict(manifest_sha256=legacy.sha(NEW_ROOT / 'MANIFEST.json'),
                        baseline_manifest_sha256=legacy.sha(GLOBAL60 / 'MANIFEST.json'),
                        parent_manifest_sha256=legacy.sha(CANONICAL / 'MANIFEST.json'))
        legacy.write(JOB / f'PREFLIGHT_{attempt}.json', dict(**identity,
            task=TASK, method=METHOD, expected_episodes=n, existing_episodes=len(preserved),
            missing_episodes=missing, canonical_pair_hashes=pairs, preserved_records=preserved,
            legacy_run_common_path=str(Path(legacy.__file__).resolve())))
        if preflight_only:
            print('GLOBAL60_PREFLIGHT_OK', len(preserved), '/', n, flush=True)
            return
        out = GLOBAL60 / 'runs' / TASK / METHOD
        out.mkdir(parents=True, exist_ok=True)
        if missing:
            # Keep the interrupted attempt's uncommitted trace/video and runtime
            # descriptor before the unchanged evaluator rewrites those paths.
            artifacts = [out / 'RUNTIME.json']
            for index in missing:
                artifacts.extend((out / 'episodes' / f'{index:04d}.plans.jsonl', out / f'episode{index}.mp4'))
            archived = {}
            for path in artifacts:
                if path.is_file():
                    target = JOB / 'attempts' / attempt / 'prior_artifacts' / path.relative_to(out)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    assert not target.exists(), target
                    shutil.copyfile(path, target)
                    assert legacy.sha(target) == legacy.sha(path)
                    archived[str(target)] = legacy.sha(target)
            legacy.write(JOB / 'attempts' / attempt / 'PRIOR_ARTIFACTS.json', archived)
            assets = legacy.read(legacy.BASE / 'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']
            cfg = dict(policy_name='fastwam_policy', task_name=TASK, task_config='demo_clean',
                ckpt_setting=assets['checkpoint'], seed=42, instruction_type='unseen', eval_num_episodes=n,
                eval_output_dir=str(out), sim_cfg_path=str(legacy.SMOKE / 'fastwam_source/configs/sim_robotwin.yaml'),
                sim_task='robotwin_uncond_3cam_384_release_1e-4', dataset_stats_path=assets['stats'],
                mixed_precision='bf16', device='cuda', action_horizon=32, replan_steps=8,
                num_inference_steps=10, sigma_shift=5., text_cfg_scale=1., negative_prompt='',
                rand_device='cpu', tiled=False, timing_enabled=True, skip_get_obs_within_replan=False)
            if (out / 'config.json').exists():
                assert legacy.read(out / 'config.json') == cfg
            else:
                legacy.write(out / 'config.json', cfg)
            env = dict(os.environ, SR_METHOD=METHOD, SR_TASK=TASK, SR_OUTPUT=str(out))
            assert env.get('PYTHONPATH', '').split(':')[0] == str(GLOBAL60)
            assert str(NEW_ROOT) not in env['PYTHONPATH'].split(':')
            log = out / f'worker_{attempt}.log'
            start = time.monotonic()
            with log.open('w') as handle:
                proc = subprocess.Popen([sys.executable, '-u', 'script/eval_policy.py', '--config', str(out / 'config.json')],
                    cwd=GLOBAL60 / 'robotwin_root', env=env, stdout=handle, stderr=subprocess.STDOUT,
                    start_new_session=True)
                try:
                    while True:
                        try:
                            code = proc.wait(timeout=30)
                            break
                        except subprocess.TimeoutExpired:
                            elapsed = time.monotonic() - start
                            progress = dict(task=TASK, method=METHOD, elapsed_seconds=round(elapsed),
                                completed_episodes=sum(legacy.episode_path(TASK, METHOD, i).exists() for i in range(n)),
                                log=str(log), **identity)
                            legacy.write(JOB / 'PROGRESS.json', progress)
                            print('GLOBAL60_PROGRESS', progress, flush=True)
                            if elapsed > 21600:
                                raise TimeoutError('Global60 baseline exceeded six-hour task limit')
                finally:
                    cleanup_process_group(proc)
                    legacy.write(JOB / f'EXIT_{attempt}.json', dict(returncode=proc.returncode,
                                 wall_s=time.monotonic() - start, **identity))
            assert code == 0, f'Global60 baseline failed; inspect {log}'
        else:
            print('GLOBAL60_ALREADY_COMPLETE', TASK, METHOD, n, flush=True)
        rows = verified_rows(n)
        assert all(rows)
        for filename, digest in {**pairs, **preserved}.items():
            assert legacy.sha(filename) == digest, f'Existing record or canonical scene changed: {filename}'
        record_hashes = {str(legacy.episode_path(TASK, METHOD, i)): legacy.sha(legacy.episode_path(TASK, METHOD, i))
                         for i in range(n)}
        legacy.write(out / 'COMPLETE.json', dict(manifest_sha256=legacy.sha(GLOBAL60 / 'MANIFEST.json'),
            episodes=n, successes=sum(row['success'] for row in rows), records=record_hashes))
        legacy.write(JOB / 'COMPLETE.json', dict(**identity, task=TASK, method=METHOD,
            rollouts=n, new_rollouts=len(missing), successes=sum(row['success'] for row in rows),
            records=record_hashes, canonical_pair_hashes=pairs, attempt=attempt))
        legacy.write(JOB / 'PROGRESS.json', dict(state='SUCCEEDED', completed_episodes=n, **identity))
        print('GLOBAL60_COMPLETE', TASK, METHOD, sum(row['success'] for row in rows), n, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()

    def stop(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise RuntimeError(f'Global60 launcher received signal {signum}')

    signal.signal(signal.SIGTERM, stop)
    try:
        main(args.preflight_only)
    except BaseException as error:
        legacy.write(JOB / 'FAILURE.json', dict(error=repr(error), traceback=traceback.format_exc()))
        raise
