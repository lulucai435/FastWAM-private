"""Run each method/task in a fresh process, preserving native evaluator logic."""
import json
import os
import subprocess
import sys
from pathlib import Path
from sr_adapter import write

ROOT = Path(__file__).resolve().parent


def main():
    attempt = Path(sys.argv[1])
    from experiment import verify
    from protocol import sha, read
    verify()
    base = ROOT.parent / 'action_residual_acs_20261019_v1'
    assets = read(base / 'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']
    for key in ('checkpoint', 'stats'):
        assert sha(assets[key]) == assets[key + '_sha']
    source = ROOT / 'fastwam_source'
    sim = source / 'third_party/RoboTwin'
    results = []
    for method in ('native_full', 'full_cg', 'global50_cg'):
        for task in ('adjust_bottle', 'click_bell'):
            out = attempt / method / task
            out.mkdir(parents=True, exist_ok=False)
            cfg = dict(policy_name='fastwam_policy', task_name=task, task_config='demo_clean',
                       ckpt_setting=assets['checkpoint'], seed=42, instruction_type='unseen',
                       eval_num_episodes=1, eval_output_dir=str(out),
                       sim_cfg_path=str(source / 'configs/sim_robotwin.yaml'),
                       sim_task='robotwin_uncond_3cam_384_release_1e-4',
                       dataset_stats_path=assets['stats'], mixed_precision='bf16', device='cuda',
                       action_horizon=32, replan_steps=8, num_inference_steps=10,
                       sigma_shift=5., text_cfg_scale=1., negative_prompt='', rand_device='cpu',
                       tiled=False, timing_enabled=True, skip_get_obs_within_replan=False)
            write(out / 'config.json', cfg)  # JSON is also valid YAML for native CLI.
            env = dict(os.environ, SR_METHOD=method, SR_TASK=task,
                       SR_ATTEMPT=str(attempt), SR_OUTPUT=str(out))
            command = [sys.executable, '-u', 'script/eval_policy.py', '--config', str(out / 'config.json')]
            print('ROLLOUT_START', method, task, flush=True)
            with (out / 'worker.log').open('w') as log:
                subprocess.run(command, cwd=sim, env=env, stdout=log,
                               stderr=subprocess.STDOUT, timeout=2400, check=True)
            row = read(out / 'episode.json')
            assert row['replans'] > 0 and row['steps'] > 0
            results.append(row)
            print('ROLLOUT_COMPLETE', json.dumps(row), flush=True)
    assert len(results) == 6
    write(attempt / 'COMPLETE.json', dict(episodes=results, smoke_only=True,
          conclusion='Pipeline smoke only; two episodes per method do not establish SR preservation'))


if __name__ == '__main__':
    main()
