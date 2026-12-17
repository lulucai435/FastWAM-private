"""Finite paired rollouts with task/method subprocess isolation and resume."""
import os
import signal
import subprocess
import sys
import time
import traceback
from run_common import ROOT, BASE, SMOKE, METHODS, read, write, sha, verify, canonical_pair, episode_path, load_episode


def cleanup_process_group(process):
    """Reap the evaluator and any ffmpeg/compiler children it left behind."""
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
        # The evaluator may exit before a descendant that ignores SIGTERM.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def handle_termination(signum, frame):
    # A repeated TERM must not interrupt child cleanup or the failure receipt.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise RuntimeError(f'Rollout launcher received signal {signum}')


def main(shard):
    verify()
    protocol = read(ROOT / 'PROTOCOL.json')
    tasks = protocol['shard_tasks'][str(shard)]
    n = protocol['episodes_per_task_method']
    job = ROOT / 'jobs' / str(shard)
    overall_start = time.monotonic()
    assets = read(BASE / 'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']
    for task in tasks:
        for index in range(n):
            canonical_pair(task, index)
        # Only the new frozen corrected124/terminal97 arm executes; historical controls are read-only.
        methods = METHODS
        for method in methods:
            if all(load_episode(task, method, index) for index in range(n)):
                print('TASK_METHOD_ALREADY_COMPLETE', task, method, flush=True)
                continue
            out = ROOT / 'runs' / task / method
            out.mkdir(parents=True, exist_ok=True)
            config = dict(policy_name='fastwam_policy', task_name=task, task_config='demo_clean',
                ckpt_setting=assets['checkpoint'], seed=42, instruction_type='unseen', eval_num_episodes=n,
                eval_output_dir=str(out), sim_cfg_path=str(SMOKE / 'fastwam_source/configs/sim_robotwin.yaml'),
                sim_task='robotwin_uncond_3cam_384_release_1e-4', dataset_stats_path=assets['stats'],
                mixed_precision='bf16', device='cuda', action_horizon=32, replan_steps=8, num_inference_steps=10,
                sigma_shift=5., text_cfg_scale=1., negative_prompt='', rand_device='cpu', tiled=False,
                timing_enabled=True, skip_get_obs_within_replan=False)
            write(out / 'config.json', config)
            env = dict(os.environ, SR_METHOD=method, SR_TASK=task, SR_OUTPUT=str(out))
            log = out / f'worker_{os.environ["ROLLOUT_ATTEMPT"]}.log'
            start = time.monotonic()
            with log.open('w') as stream:
                process = subprocess.Popen([sys.executable, '-u', 'script/eval_policy.py', '--config', str(out/'config.json')],
                    cwd=ROOT/'robotwin_root', env=env, stdout=stream, stderr=subprocess.STDOUT,
                    start_new_session=True)
                try:
                    while True:
                        try:
                            code = process.wait(timeout=30)
                            break
                        except subprocess.TimeoutExpired:
                            progress = dict(task=task, method=method, elapsed_seconds=round(time.monotonic()-start),
                                completed_episodes=sum(episode_path(task,method,i).exists() for i in range(n)), log=str(log))
                            write(job/'PROGRESS.json', progress)
                            print('ROLLOUT_PROGRESS', progress, flush=True)
                            if time.monotonic()-start > protocol['task_method_timeout_seconds'] or time.monotonic()-overall_start > protocol['max_running_seconds']:
                                raise TimeoutError('Task/method exceeded configured finite timeout')
                finally:
                    cleanup_process_group(process)
                    write(out/f'EXIT_{os.environ["ROLLOUT_ATTEMPT"]}.json',
                          dict(returncode=process.returncode, wall_s=time.monotonic()-start))
            assert code == 0, f'{task}/{method} failed; inspect {log}'
            rows = [load_episode(task,method,i) for i in range(n)]
            assert all(rows)
            write(out/'COMPLETE.json', dict(manifest_sha256=sha(ROOT/'MANIFEST.json'), episodes=n,
                successes=sum(r['success'] for r in rows),
                records={str(episode_path(task,method,i)):sha(episode_path(task,method,i)) for i in range(n)}))
            print('TASK_METHOD_COMPLETE', task, method, sum(r['success'] for r in rows), n, flush=True)
    subprocess.run([sys.executable, str(ROOT/'analyze.py'), '--final'], check=True)
    write(job/'COMPLETE.json', dict(manifest_sha256=sha(ROOT/'MANIFEST.json'), tasks=tasks,
                                  rollouts=len(tasks)*n*len(METHODS), methods=list(METHODS)))


if __name__ == '__main__':
    shard = int(sys.argv[1])
    assert str(shard) in read(ROOT / 'PROTOCOL.json')['shard_tasks']
    signal.signal(signal.SIGTERM, handle_termination)
    try:
        main(shard)
    except BaseException as error:
        write(ROOT/'jobs'/str(shard)/'FAILURE.json', dict(error=repr(error), traceback=traceback.format_exc()))
        raise
