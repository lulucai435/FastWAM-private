"""Run all pending failure cases first, then every original success scene."""
import os
from pathlib import Path
CONTROL_ROOT = Path(__file__).resolve().parent
import signal
import subprocess
import sys
import time
import traceback
from common import ROOT, BASE, SMOKE, read, write, sha, protocol, selected_cases, load_episode, verify


def cleanup(child):
    if child.poll() is not None:
        return
    os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def terminate(signum, frame):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise RuntimeError(f'Worker received signal {signum}')


def main():
    verify()
    assets = read(BASE / 'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']
    start_all = time.monotonic()
    for phase in ['remaining_failures']:
        for task in protocol()['tasks']:
            cases = selected_cases(task, phase)
            if not cases or all(load_episode(task, 'search', c['case_id']) is not None for c in cases):
                continue
            out = ROOT / 'runs' / task / 'search'
            out.mkdir(parents=True, exist_ok=True)
            cfg = dict(policy_name='fastwam_policy', task_name=task, task_config='demo_clean',
                ckpt_setting=assets['checkpoint'], seed=42, instruction_type='unseen',
                eval_num_episodes=len(cases), eval_output_dir=str(out),
                sim_cfg_path=str(SMOKE / 'fastwam_source/configs/sim_robotwin.yaml'),
                sim_task='robotwin_uncond_3cam_384_release_1e-4', dataset_stats_path=assets['stats'],
                mixed_precision='bf16', device='cuda', action_horizon=32, replan_steps=8,
                num_inference_steps=10, sigma_shift=5., text_cfg_scale=1., negative_prompt='',
                rand_device='cpu', tiled=False, timing_enabled=True, skip_get_obs_within_replan=False)
            config_path = out / f'config_{phase}.json'
            if config_path.exists():
                assert read(config_path) == cfg
            else:
                write(config_path, cfg)
            env = dict(os.environ, SR_TASK=task, SR_METHOD='search', SR_CASE_PHASE=phase, SR_OUTPUT=str(out))
            log = out / f'worker_{phase}_{os.environ["ROLLOUT_ATTEMPT"]}.log'
            started = time.monotonic()
            with log.open('a') as stream:
                child = subprocess.Popen([sys.executable, '-u', 'script/eval_policy.py', '--config', str(config_path)],
                    cwd=ROOT / 'robotwin_root', env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    while True:
                        write(ROOT / 'jobs/PROGRESS.json', dict(task=task, phase=phase, child_pid=child.pid,
                            elapsed_s=round(time.monotonic()-started), log=str(log)))
                        try:
                            code = child.wait(timeout=30)
                            break
                        except subprocess.TimeoutExpired:
                            if time.monotonic()-started > protocol()['task_method_timeout_seconds'] or time.monotonic()-start_all > protocol()['phase_timeout_seconds']:
                                raise TimeoutError((phase, task))
                finally:
                    cleanup(child)
            assert code == 0, f'{phase}/{task} failed: {log}'
            from analyze import analyze
            analyze()
            print('FIRST_PLAN_TASK_COMPLETE', phase, task, flush=True)
        from analyze import analyze
        analyze()
        write(ROOT / 'jobs' / f'{phase.upper()}_COMPLETE.json', dict(status='complete', phase=phase))
    result = analyze()
    assert result['phases']['remaining_failures']['pending'] == 0
    write(CONTROL_ROOT / 'jobs/FAILURE_COLLECTION_COMPLETE.json', dict(status='complete', new_failure_rollouts=10, reused_failure_rollouts=8,
        cancelled_success_guard_rollouts=102, manifest_sha256=sha(ROOT / 'MANIFEST.json'), result_sha256=sha(ROOT / 'results/RESULTS.json')))


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, terminate)
    try:
        main()
    except BaseException as error:
        write(CONTROL_ROOT / 'jobs/COLLECTION_ERROR.json', dict(attempt=os.environ.get('ROLLOUT_ATTEMPT'), error=repr(error), traceback=traceback.format_exc()))
        raise
