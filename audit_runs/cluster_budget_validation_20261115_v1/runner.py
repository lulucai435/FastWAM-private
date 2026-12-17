"""Admit all fresh scenes, freeze them, then run every predeclared controller."""
import os
import signal
import subprocess
import sys
import time
import traceback
from common import ROOT, BASE, SMOKE, protocol, cases, read, write, sha, verify, load_episode, pair_path


def cleanup(process):
    if process.poll() is not None: return
    try: os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError: process.wait(); return
    try: process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try: os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        process.wait()


def terminate(signum, frame):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise RuntimeError(f'Worker received signal {signum}')


def run_task(task, phase, overall_started):
    p = protocol(); method = 'admit' if phase == 'admit' else 'search'
    n = len(p['scene_ids']) if phase == 'admit' else len(cases(task))
    if all(load_episode(task, method, i) for i in range(n)): return
    assets = read(BASE / 'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']
    out = ROOT / 'runs' / task / method; out.mkdir(parents=True, exist_ok=True)
    cfg = dict(policy_name='fastwam_policy', task_name=task, task_config='demo_clean',
        ckpt_setting=assets['checkpoint'], seed=42, instruction_type='unseen', eval_num_episodes=n,
        eval_output_dir=str(out), sim_cfg_path=str(SMOKE / 'fastwam_source/configs/sim_robotwin.yaml'),
        sim_task='robotwin_uncond_3cam_384_release_1e-4', dataset_stats_path=assets['stats'],
        mixed_precision='bf16', device='cuda', action_horizon=32, replan_steps=8,
        num_inference_steps=10, sigma_shift=5., text_cfg_scale=1., negative_prompt='', rand_device='cpu',
        tiled=False, timing_enabled=True, skip_get_obs_within_replan=False)
    config = out / 'config.json'; write(config, cfg)
    env = dict(os.environ, VALIDATION_PHASE=phase, SR_METHOD=method, SR_TASK=task, SR_OUTPUT=str(out))
    log = out / f"worker_{os.environ['ROLLOUT_ATTEMPT']}.log"
    started = time.monotonic()
    timeout = p['admission_timeout_seconds'] if phase == 'admit' else p['task_timeout_seconds']
    with log.open('a') as stream:
        process = subprocess.Popen([sys.executable, '-u', 'script/eval_policy.py', '--config', str(config)],
            cwd=ROOT / 'robotwin_root', env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                write(ROOT / 'jobs/PROGRESS.json', dict(phase=phase, task=task,
                    elapsed_s=round(time.monotonic()-started), total_elapsed_s=round(time.monotonic()-overall_started), log=str(log)))
                try: code = process.wait(timeout=30); break
                except subprocess.TimeoutExpired:
                    if time.monotonic()-started > timeout or time.monotonic()-overall_started > p['phase_timeout_seconds']:
                        raise TimeoutError((phase, task))
        finally: cleanup(process)
    assert code == 0, f'{phase} {task} failed: {log}'
    assert all(load_episode(task, method, i) for i in range(n))
    print('TASK_PHASE_COMPLETE', phase, task, flush=True)


def freeze_scenes():
    p = protocol(); used = read(ROOT / 'USED_SEEDS.json'); files = {}; seeds_by_task = {}
    for task in p['tasks']:
        seeds = []
        for scene in p['scene_ids']:
            path = pair_path(task, scene); record = read(path)
            assert record['manifest_sha256'] == sha(ROOT / 'MANIFEST.json')
            assert record['episode_id'] == scene
            seed = record['scene_seed']
            assert seed not in used[task]
            assert p['seed_start'] <= seed < p['seed_start'] + p['max_seed_candidates']
            seeds.append(seed); files[str(path)] = sha(path)
        assert seeds == sorted(set(seeds)), 'Admit sequential distinct seeds, no outcome-based replacement'
        seeds_by_task[task] = seeds
    value = dict(manifest_sha256=sha(ROOT / 'MANIFEST.json'), files=files,
        scenes=len(files), seeds_by_task=seeds_by_task,
        excluded_seeds_sha256=sha(ROOT / 'USED_SEEDS.json'),
        policy_outcomes_used_for_admission=False, all_scenes_frozen_before_policy=True)
    target = ROOT / 'SCENES_COMPLETE.json'
    if target.exists(): assert read(target) == value
    else: write(target, value)
    return value


def main():
    verify(); started = time.monotonic()
    os.environ['VALIDATION_PHASE'] = 'admit'
    for task in protocol()['tasks']: run_task(task, 'admit', started)
    scenes = freeze_scenes()
    print('FRESH_SCENES_FROZEN', scenes['scenes'], flush=True)
    os.environ['VALIDATION_PHASE'] = 'rollout'
    for task in protocol()['tasks']:
        run_task(task, 'rollout', started)
        from analyze import analyze
        analyze()
    from analyze import analyze
    result = analyze()
    assert result['pending_cases'] == 0
    write(ROOT / 'jobs/COMPLETE.json', dict(status='complete', completed_rollouts=result['completed_rollouts'],
        manifest_sha256=sha(ROOT / 'MANIFEST.json'), results_sha256=sha(ROOT / 'results/RESULTS.json')))


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, terminate)
    try: main()
    except BaseException as error:
        write(ROOT / 'jobs/FAILURE.json', dict(error=repr(error), traceback=traceback.format_exc()))
        raise
