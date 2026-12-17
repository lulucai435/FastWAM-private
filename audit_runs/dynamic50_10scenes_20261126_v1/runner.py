"""Run one task's three frozen policies on its ten previously admitted scenes."""
import os
from pathlib import Path
import signal
import subprocess
import sys
from common import ROOT, SMOKE, BASE, cases, protocol, job_dir, load_episode, pair_path, read, sha, verify, write
from prepare import import_history
from native_recovery import camera_setup_crashed


def run(task, attempt):
    verify()
    design = protocol()
    declared = cases(task)
    missing = [scene for scene in range(10) if not pair_path(task,3*scene).exists()]
    if missing:
        print('WAITING_FOR_SOURCE',task,missing,flush=True)
        return 75
    matched,copied = import_history(task)
    print('LEGACY_SCENES_AND_NEWLY_REUSED',task,matched,copied,flush=True)
    assets = read(BASE/'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']
    out = ROOT/'runs'/task/'search'
    out.mkdir(parents=True,exist_ok=True)
    cfg = dict(policy_name='fastwam_policy',task_name=task,task_config='demo_clean',ckpt_setting=assets['checkpoint'],
               seed=42,instruction_type='unseen',eval_num_episodes=len(declared),eval_output_dir=str(out),
               sim_cfg_path=str(SMOKE/'fastwam_source/configs/sim_robotwin.yaml'),
               sim_task='robotwin_uncond_3cam_384_release_1e-4',dataset_stats_path=assets['stats'],
               mixed_precision='bf16',device='cuda',action_horizon=32,replan_steps=8,num_inference_steps=10,
               sigma_shift=5.,text_cfg_scale=1.,negative_prompt='',rand_device='cpu',tiled=False,
               timing_enabled=True,skip_get_obs_within_replan=False)
    cfgpath = out/'config.json'
    if cfgpath.exists():
        assert read(cfgpath) == cfg
    else:
        write(cfgpath,cfg)
    if not all(load_episode(task,'search',c['case_id']) is not None for c in declared):
        env = dict(os.environ,SR_METHOD='search',SR_TASK=task,SR_OUTPUT=str(out))
        log = out/f'worker_{attempt}.log'
        cmd = [sys.executable,'-u','script/eval_policy.py','--config',str(cfgpath)]
        for number in (1,2):
            with log.open('ab') as output:
                offset = output.tell()
                child = subprocess.Popen(cmd,cwd=ROOT/'robotwin_root',env=env,stdout=output,
                                         stderr=subprocess.STDOUT,start_new_session=True)
                write(job_dir(task)/'PROGRESS.json',dict(task=task,phase='rollout',child_pid=child.pid,
                                                        attempt=attempt,camera_attempt=number,log=str(log)))
                try:
                    code = child.wait(timeout=design['task_method_timeout_seconds'])
                finally:
                    if child.poll() is None:
                        os.killpg(child.pid,signal.SIGTERM)
                        try:
                            child.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid,signal.SIGKILL)
                            child.wait()
            if code == 0:
                break
            if number == 2 or not camera_setup_crashed(code,log,offset):
                raise RuntimeError(f'{task} failed with {code}: {log}')
    assert all(load_episode(task,'search',c['case_id']) is not None for c in declared)
    from analyze import analyze
    analyze(task)
    write(job_dir(task)/'COMPLETE.json',dict(task=task,rollouts=len(declared),manifest_sha256=sha(ROOT/'MANIFEST.json')))
    print('DYNAMIC_TASK_COMPLETE',task,len(declared),flush=True)
    return 0


if __name__ == '__main__':
    def stop(signum, frame):
        raise InterruptedError(f'Received signal {signum}')
    signal.signal(signal.SIGTERM,stop)
    sys.exit(run(*sys.argv[1:]))
