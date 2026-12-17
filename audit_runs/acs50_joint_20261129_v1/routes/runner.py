"""Evaluate published scene IDs for exactly one arm and task; validate before resuming."""
import fcntl
import json
import os
import signal
import subprocess
import sys

from common import (BASE, ROUTES, SMOKE, SOURCE, bank, existing_pair, load_episode,
                    outdir, protocol, read, write)

sys.path.insert(1, str(SOURCE))
from native_recovery import camera_setup_crashed


def run():
    task,arm,attempt = (os.environ[key] for key in ('SR_TASK','SR_ARM','ROLLOUT_ATTEMPT'))
    out = outdir(arm,task)
    out.mkdir(parents=True,exist_ok=True)
    bank(task,arm)
    scenes = [int(n) for n in os.environ.get('SR_SCENES','0,1,2,3,4,5,6,7,8,9').split(',')]
    assert scenes and len(set(scenes)) == len(scenes) and all(i in range(10) for i in scenes)
    with (out/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        published = [i for i in scenes if existing_pair(task,i) is not None]
        pending = [i for i in published if load_episode(task,i) is None]
        if pending:
            outlog = out/'attempts'/attempt
            outlog.mkdir(exist_ok=True,parents=True)
            assets = read(BASE/'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']
            env = dict(os.environ,SR_METHOD='search',SR_OUTPUT=str(out),SR_CASE_IDS=json.dumps(pending))
            cfg = dict(policy_name='fastwam_policy',task_name=task,task_config='demo_clean',ckpt_setting=assets['checkpoint'],
                       seed=42,instruction_type='unseen',eval_num_episodes=len(pending),eval_output_dir=str(out),
                       sim_cfg_path=str(SMOKE/'fastwam_source/configs/sim_robotwin.yaml'),sim_task='robotwin_uncond_3cam_384_release_1e-4',
                       dataset_stats_path=assets['stats'],mixed_precision='bf16',device='cuda',action_horizon=32,replan_steps=8,
                       num_inference_steps=10,sigma_shift=5.,text_cfg_scale=1.,negative_prompt='',rand_device='cpu',tiled=False,
                       timing_enabled=True,skip_get_obs_within_replan=False)
            cfgfile = outlog/'config.json'
            write(cfgfile,cfg)
            cmd = ['bash',str(ROUTES/'runtime_env.sh'),str(ROUTES/'eval_joint.py'),'--config',str(cfgfile)]
            for trial in range(2):
                log = outlog/f'worker_{trial+1}.log'
                print('RUN',arm,task,pending,'log',log,flush=True)
                with log.open('ab') as stream:
                    offset = stream.tell()
                    child = subprocess.Popen(cmd,cwd=SOURCE/'robotwin_root',env=env,stdout=stream,
                                             stderr=subprocess.STDOUT,start_new_session=True)
                    try:
                        code = child.wait(timeout=protocol()['task_method_timeout_seconds'])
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
                if trial == 1 or not camera_setup_crashed(code,log,offset):
                    raise RuntimeError(f'{arm} {task} child exited {code}, see {log}')
            assert all(load_episode(task,i) is not None for i in pending)
        print('VERIFIED',arm,task,len(published),'of',len(scenes),flush=True)
        return 0 if len(published) == len(scenes) else 75


if __name__ == '__main__':
    sys.exit(run())
