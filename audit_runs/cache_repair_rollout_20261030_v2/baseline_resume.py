"""Resume only the missing canonical dustbin Global50 baseline with old code.

The original recovery_v3 evaluator/adapter produce original-manifest records.
This new job merely supplies a bounded launcher and additional provenance.
"""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

NEW_ROOT = Path(__file__).resolve().parent
CANONICAL = NEW_ROOT.parent / 'global_dynamic_rollout_20261026_v1'
RECOVERY = CANONICAL / 'recovery_v3'
# Script-directory precedence would otherwise import the repair run_common.
sys.path.insert(0, str(RECOVERY))
import run_common as legacy

TASK = 'put_bottles_dustbin'
METHOD = 'global50_cg'
JOB = NEW_ROOT / 'jobs/baseline'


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
    for filename, digest in pins.items():
        assert legacy.sha(filename) == digest, filename
    assert Path(legacy.__file__).resolve() == (RECOVERY / 'run_common.py').resolve()
    legacy.verify()
    print('BASELINE_MANIFESTS_VERIFIED', len(pins), flush=True)


def canonical_pairs(n):
    pins = {}
    for index in range(n):
        path = CANONICAL / 'pairs' / TASK / f'{index:04d}.json'
        assert path.is_file(), f'Missing canonical pair; do not generate a replacement: {path}'
        pair = legacy.read(path)
        assert pair['episode_id'] == index
        assert pair['manifest_sha256'] == legacy.sha(CANONICAL / 'MANIFEST.json')
        if 'admission_amendment_sha256' in pair:
            assert pair['admission_amendment_sha256'] == legacy.sha(RECOVERY / 'MANIFEST.json')
            assert pair['pairing_base_manifest_sha256'] == legacy.sha(CANONICAL / 'recovery_v2/MANIFEST.json')
        pins[str(path)] = legacy.sha(path)
    return pins


def verified_rows(n):
    rows = [legacy.load_episode(TASK, METHOD, index) for index in range(n)]
    for index, row in enumerate(rows):
        if row is None:
            continue
        assert row['scene_seed'] == legacy.read(CANONICAL / 'pairs' / TASK / f'{index:04d}.json')['scene_seed']
        assert all(plan['budget'] == 50 and plan['layer_calls'] == 165 for plan in row['plans'])
    return rows


def main(preflight_only=False):
    verify_new_manifest()
    protocol = legacy.read(CANONICAL / 'PROTOCOL.json')
    n = protocol['episodes_per_task_method']
    assert n == 20 and METHOD in legacy.METHODS
    JOB.mkdir(parents=True, exist_ok=True)
    # Prevent accidental duplicate launchers for this necessary baseline fill.
    with (JOB / 'RUN.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pairs = canonical_pairs(n)
        previous = verified_rows(n)
        preserved = {str(legacy.episode_path(TASK, METHOD, i)): legacy.sha(legacy.episode_path(TASK, METHOD, i))
                     for i, row in enumerate(previous) if row is not None}
        attempt = os.environ.get('ROLLOUT_ATTEMPT', f'preflight-{os.getpid()}')
        identity = dict(manifest_sha256=legacy.sha(NEW_ROOT / 'MANIFEST.json'),
                        baseline_manifest_sha256=legacy.sha(CANONICAL / 'MANIFEST.json'),
                        recovery_manifest_sha256=legacy.sha(RECOVERY / 'MANIFEST.json'))
        legacy.write(JOB / f'PREFLIGHT_{attempt}.json', dict(**identity,
            task=TASK, method=METHOD, expected_episodes=n, existing_episodes=len(preserved),
            missing_episodes=[i for i, row in enumerate(previous) if row is None],
            canonical_pair_hashes=pairs, preserved_records=preserved,
            legacy_run_common_path=str(Path(legacy.__file__).resolve())))
        if preflight_only:
            print('BASELINE_PREFLIGHT_OK', len(preserved), '/', n, flush=True)
            return
        out = CANONICAL / 'runs' / TASK / METHOD
        out.mkdir(parents=True, exist_ok=True)
        if len(preserved) < n:
            assets = legacy.read(legacy.BASE / 'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']
            cfg = dict(policy_name='fastwam_policy', task_name=TASK, task_config='demo_clean',
                ckpt_setting=assets['checkpoint'], seed=42, instruction_type='unseen', eval_num_episodes=n,
                eval_output_dir=str(out), sim_cfg_path=str(legacy.SMOKE / 'fastwam_source/configs/sim_robotwin.yaml'),
                sim_task='robotwin_uncond_3cam_384_release_1e-4', dataset_stats_path=assets['stats'],
                mixed_precision='bf16', device='cuda', action_horizon=32, replan_steps=8,
                num_inference_steps=10, sigma_shift=5., text_cfg_scale=1., negative_prompt='',
                rand_device='cpu', tiled=False, timing_enabled=True, skip_get_obs_within_replan=False)
            legacy.write(out / 'config.json', cfg)
            env = dict(os.environ, SR_METHOD=METHOD, SR_TASK=TASK, SR_OUTPUT=str(out))
            assert env.get('PYTHONPATH', '').split(':')[0] == str(RECOVERY)
            assert str(NEW_ROOT) not in env['PYTHONPATH'].split(':')
            log = out / f'worker_{attempt}.log'
            start = time.monotonic()
            with log.open('w') as handle:
                proc = subprocess.Popen([sys.executable, '-u', 'script/eval_policy.py', '--config', str(out / 'config.json')],
                    cwd=RECOVERY / 'robotwin_root', env=env, stdout=handle, stderr=subprocess.STDOUT,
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
                            print('BASELINE_PROGRESS', progress, flush=True)
                            if elapsed > 21600:
                                raise TimeoutError('Global50 baseline exceeded six-hour task limit')
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
            legacy.write(JOB / f'EXIT_{attempt}.json', dict(returncode=code,
                         wall_s=time.monotonic() - start, **identity))
            assert code == 0, f'Baseline failed; inspect {log}'
        else:
            print('BASELINE_ALREADY_COMPLETE', TASK, METHOD, n, flush=True)
        rows = verified_rows(n)
        assert all(rows)
        for filename, digest in {**pairs, **preserved}.items():
            assert legacy.sha(filename) == digest, f'Existing record or canonical scene changed: {filename}'
        record_hashes = {str(legacy.episode_path(TASK, METHOD, i)): legacy.sha(legacy.episode_path(TASK, METHOD, i))
                         for i in range(n)}
        legacy.write(out / 'COMPLETE.json', dict(manifest_sha256=legacy.sha(CANONICAL / 'MANIFEST.json'),
            episodes=n, successes=sum(row['success'] for row in rows), records=record_hashes))
        legacy.write(JOB / 'COMPLETE.json', dict(**identity, task=TASK, method=METHOD,
            rollouts=n, new_rollouts=n - len(preserved), successes=sum(row['success'] for row in rows),
            records=record_hashes, canonical_pair_hashes=pairs, attempt=attempt))
        legacy.write(JOB / 'PROGRESS.json', dict(state='SUCCEEDED', completed_episodes=n, **identity))
        print('BASELINE_COMPLETE', TASK, METHOD, sum(row['success'] for row in rows), n, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    def stop(signum, frame):
        raise RuntimeError(f'Baseline launcher received signal {signum}')
    signal.signal(signal.SIGTERM, stop)
    try:
        main(args.preflight_only)
    except BaseException as error:
        legacy.write(JOB / 'FAILURE.json', dict(error=repr(error), traceback=traceback.format_exc()))
        raise
