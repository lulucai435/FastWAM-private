"""One sequential task process per task, all declared arms, resumable episodes."""
import os
import signal
import subprocess
import sys
import time
import traceback
from common import ROOT, BASE, SMOKE, cases, protocol, read, write, sha, verify, load_episode


def cleanup(child):
    if child.poll() is not None:return
    try:os.killpg(child.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:child.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        child.wait()


def terminate(signum,frame):
    signal.signal(signal.SIGTERM,signal.SIG_IGN)
    raise RuntimeError(f'Worker received signal {signum}')


def main():
    verify(); assets=read(BASE/'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']; overall=time.monotonic()
    for task in protocol()['tasks']:
        cc=cases(task); out=ROOT/'runs'/task/'search';out.mkdir(parents=True,exist_ok=True)
        if all(load_episode(task,'search',c['case_id']) is not None for c in cc):continue
        cfg=dict(policy_name='fastwam_policy',task_name=task,task_config='demo_clean',ckpt_setting=assets['checkpoint'],
                 seed=42,instruction_type='unseen',eval_num_episodes=len(cc),eval_output_dir=str(out),
                 sim_cfg_path=str(SMOKE/'fastwam_source/configs/sim_robotwin.yaml'),
                 sim_task='robotwin_uncond_3cam_384_release_1e-4',dataset_stats_path=assets['stats'],mixed_precision='bf16',
                 device='cuda',action_horizon=32,replan_steps=8,num_inference_steps=10,sigma_shift=5.,text_cfg_scale=1.,
                 negative_prompt='',rand_device='cpu',tiled=False,timing_enabled=True,skip_get_obs_within_replan=False)
        config_path=out/'config.json'
        if config_path.exists():assert read(config_path)==cfg
        else:write(config_path,cfg)
        env=dict(os.environ,SR_METHOD='search',SR_TASK=task,SR_OUTPUT=str(out))
        log=out/f"worker_{os.environ['ROLLOUT_ATTEMPT']}.log"; start=time.monotonic()
        with log.open('a') as stream:
            child=subprocess.Popen([sys.executable,'-u','script/eval_policy.py','--config',str(config_path)],
                cwd=ROOT/'robotwin_root',env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while True:
                    write(ROOT/'jobs/PROGRESS.json',dict(task=task,phase='admission_or_rollout',
                        child_pid=child.pid,elapsed_s=round(time.monotonic()-start),log=str(log)))
                    try:code=child.wait(timeout=30);break
                    except subprocess.TimeoutExpired:
                        if time.monotonic()-start>protocol()['task_method_timeout_seconds'] or time.monotonic()-overall>protocol()['phase_timeout_seconds']:
                            raise TimeoutError(task)
            finally:cleanup(child)
        assert code==0,f'{task} failed: {log}'
        from analyze import analyze
        analyze()
        subprocess.run([sys.executable,str(ROOT.parent/'rescue_trigger_discovery_20261119_v1/score_window_predictions.py')],check=True)
        print('STAGE_TASK_COMPLETE',task,flush=True)
    from analyze import analyze
    result=analyze();assert result['pending_cases']==0 and result['status']=='complete'
    subprocess.run([sys.executable,str(ROOT.parent/'rescue_trigger_discovery_20261119_v1/score_window_predictions.py')],check=True)
    write(ROOT/'jobs/COMPLETE.json',dict(status='complete',rollouts=protocol()['maximum_rollouts'], referenced_windows=len(read(ROOT/'CASES.json')['existing_interventions']),
        manifest_sha256=sha(ROOT/'MANIFEST.json'),result_sha256=sha(ROOT/'results/RESULTS.json')))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,terminate)
    try:main()
    except BaseException as error:
        write(ROOT/'jobs/FAILURE.json',dict(attempt=os.environ.get('ROLLOUT_ATTEMPT'),error=repr(error),traceback=traceback.format_exc()))
        raise
