"""Finite single-GPU phases. Resume complete canonical episodes, never partial history."""
import os
import signal
import subprocess
import sys
import time
import traceback
from common import ROOT,BASE,SMOKE,protocol,read,write,sha,verify,load_episode,pair_path,scene_id

def cleanup(process):
    try:os.killpg(process.pid,signal.SIGTERM)
    except ProcessLookupError:process.wait();return
    try:process.wait(timeout=30)
    except subprocess.TimeoutExpired:pass
    finally:
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        process.wait()

def terminate(signum,frame):
    signal.signal(signal.SIGTERM,signal.SIG_IGN)
    raise RuntimeError(f'Worker received signal {signum}')

def child(command,cwd,env,log,timeout,progress):
    start=time.monotonic();log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as stream:
        p=subprocess.Popen(command,cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while True:
                write(ROOT/'jobs/PROGRESS.json',dict(**progress,elapsed_s=round(time.monotonic()-start),log=str(log)))
                try:code=p.wait(timeout=30);break
                except subprocess.TimeoutExpired:
                    if time.monotonic()-start>timeout:raise TimeoutError(str(progress))
        finally:cleanup(p)
    assert code==0,f'{progress} exited {code}; inspect {log}'

def phase(name,methods):
    p=protocol();os.environ['TEMPORAL_PHASE']=name
    assets=read(BASE/'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin'];start=time.monotonic()
    for task in p['tasks']:
        for method in methods:
            n=len(p['phase_scene_ids'][name])
            if all(load_episode(task,method,i) for i in range(n)):continue
            out=ROOT/'runs'/task/method;out.mkdir(parents=True,exist_ok=True)
            cfg=dict(policy_name='fastwam_policy',task_name=task,task_config='demo_clean',ckpt_setting=assets['checkpoint'],
                seed=42,instruction_type='unseen',eval_num_episodes=n,eval_output_dir=str(out),
                sim_cfg_path=str(SMOKE/'fastwam_source/configs/sim_robotwin.yaml'),
                sim_task='robotwin_uncond_3cam_384_release_1e-4',dataset_stats_path=assets['stats'],mixed_precision='bf16',
                device='cuda',action_horizon=32,replan_steps=8,num_inference_steps=10,sigma_shift=5.,text_cfg_scale=1.,
                negative_prompt='',rand_device='cpu',tiled=False,timing_enabled=True,skip_get_obs_within_replan=False)
            config=out/f'config_{name}.json';write(config,cfg)
            env=dict(os.environ,SR_METHOD=method,SR_TASK=task,SR_OUTPUT=str(out))
            remaining=p['phase_timeout_seconds']-(time.monotonic()-start)
            assert remaining>0,'Phase timeout'
            child([sys.executable,'-u','script/eval_policy.py','--config',str(config)],ROOT/'robotwin_root',env,
                out/f'{name}_{os.environ["ROLLOUT_ATTEMPT"]}.log',min(remaining,p['task_method_timeout_seconds']),
                dict(phase=name,task=task,method=method))
            assert all(load_episode(task,method,i) for i in range(n))
            print('PHASE_TASK_COMPLETE',name,task,method,flush=True)
            subprocess.run([sys.executable,str(ROOT/'analyze.py')],check=True)

def script(filename,*args):
    child([sys.executable,'-u',str(ROOT/filename),*args],BASE/'source',dict(os.environ),
        ROOT/'jobs'/os.environ['ROLLOUT_ATTEMPT']/f'{filename}.log',protocol()['phase_timeout_seconds'],dict(phase=filename,args=args))

def main():
    verify()
    from common import bundle
    bundle()
    if not (ROOT/'benchmark/COMPLETE.json').exists():script('benchmark.py')
    phase('pilot',protocol()['methods'])
    script('analyze.py','--final')
    write(ROOT/'jobs/COMPLETE.json',dict(status='complete',rollouts=protocol()['expected_rollouts'],
        manifest_sha256=sha(ROOT/'MANIFEST.json'),results_receipt_sha256=sha(ROOT/'results/COMPLETE.json')))

if __name__=='__main__':
    signal.signal(signal.SIGTERM,terminate)
    try:main()
    except BaseException as e:
        write(ROOT/'jobs/FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()))
        raise
