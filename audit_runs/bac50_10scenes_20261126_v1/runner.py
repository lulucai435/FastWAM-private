"""Evaluate available source scenes. Exit 75 if specified scenes are unpublished."""
import fcntl
import json
import os
import signal
import subprocess
from common import ARMS, BASE, ROOT, SOURCE, SMOKE, cases, existing_pair, job_dir, load_episode, protocol, read, sha, write
from native_recovery import camera_setup_crashed


def run_child(cmd, env, log, timeout):
    with log.open('ab') as stream:
        start_offset = stream.tell()
        child = subprocess.Popen(cmd, cwd=SOURCE/'robotwin_root', env=env, stdout=stream,
                                 stderr=subprocess.STDOUT,start_new_session=True)
        try:
            code=child.wait(timeout=timeout)
        finally:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL)
                    child.wait()
        return code, camera_setup_crashed(code,log,start_offset)


def run_arm(task, scenes, attempt, arm):
    directory=job_dir(task,arm)
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'worker.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('TASK_BUSY',task,arm,flush=True)
            return False
        published={scene for scene in scenes if existing_pair(task,scene) is not None}
        from reuse import import_if_identical
        for c in cases(task):
            if c['scene_id'] in published and c['arm'] == arm and c['scene_id'] < 2:
                import_if_identical(task, c)
        assets=read(BASE/'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']
        pending=[c['case_id'] for c in cases(task) if c['scene_id'] in published and c['arm']==arm
                 and load_episode(task,c['case_id']) is None]
        if pending:
            out=ROOT/'runs'/task/'search'/arm/attempt
            out.mkdir(exist_ok=True,parents=True)
            cfg=dict(policy_name='fastwam_policy',task_name=task,task_config='demo_clean',
                     ckpt_setting=assets['checkpoint'],seed=42,instruction_type='unseen',
                     eval_num_episodes=len(pending),eval_output_dir=str(out),
                     sim_cfg_path=str(SMOKE/'fastwam_source/configs/sim_robotwin.yaml'),
                     sim_task='robotwin_uncond_3cam_384_release_1e-4',dataset_stats_path=assets['stats'],
                     mixed_precision='bf16',device='cuda',action_horizon=32,replan_steps=8,
                     num_inference_steps=10,sigma_shift=5.,text_cfg_scale=1.,negative_prompt='',
                     rand_device='cpu',tiled=False,timing_enabled=True,skip_get_obs_within_replan=False)
            cfgpath=out/'config.json'
            write(cfgpath,cfg)
            env=dict(os.environ,SR_METHOD='search',SR_TASK=task,SR_ARM=arm,SR_OUTPUT=str(out),
                     SR_CASE_IDS=json.dumps(pending))
            cmd=['bash',str(ROOT/'runtime_env.sh'),str(ROOT/'eval_paired.py'),'--config',str(cfgpath)]
            for number in (1,2):
                log=out/f'worker_{number}.log'
                write(directory/'PROGRESS.json',dict(phase='rollout', task=task, arm=arm, cases=pending, log=str(log),
                                                     attempt=attempt,camera_attempt=number))
                code,camera=run_child(cmd,env,log,protocol()['task_method_timeout_seconds'])
                if code==0:
                    break
                if number==2 or not camera:
                    raise RuntimeError(f'{task} {arm} exited {code}: {log}')
            assert all(load_episode(task,i) is not None for i in pending)
        missing=sorted(set(scenes)-published)
        if missing:
            write(directory/'WAITING.json',dict(unpublished_scenes=missing,source=str(SOURCE/'pairs'/task)))
        arm_cases=[c for c in cases(task) if c['arm']==arm]
        complete=all(load_episode(task,c['case_id']) is not None for c in arm_cases)
        if complete:
            write(directory/'COMPLETE.json',dict(task=task,arm=arm,rollouts=len(arm_cases),manifest_sha256=sha(ROOT/'MANIFEST.json')))
        return not missing


def run_task(task, scenes, attempt, arms=ARMS):
    ready = [run_arm(task, scenes, attempt, arm) for arm in arms]
    if all((job_dir(task, arm)/'COMPLETE.json').exists() for arm in ARMS):
        write(job_dir(task)/'COMPLETE.json', dict(task=task, rollouts=len(cases(task)),
                                                manifest_sha256=sha(ROOT/'MANIFEST.json')))
    return all(ready)


