"""One task shard, separate model processes, durable episode-level continuation."""
import os
import subprocess
import sys
import time
import traceback
from run_common import *

def main(shard):
    verify();protocol=read(ROOT/'PROTOCOL.json');n=protocol['episodes_per_task_method']
    tasks=protocol['task_order'];job=ROOT/'jobs'/str(shard);method=METHODS[shard]
    assets=read(BASE/'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']
    for task in tasks:
        dependency_start=time.monotonic()
        while not all(pair_path(task,i).exists() for i in range(n)):
            missing=[i for i in range(n) if not pair_path(task,i).exists()]
            write(job/'PROGRESS.json',dict(task=task,method=method,state='WAITING_FOR_CANONICAL_SCENES',missing=missing))
            print('WAITING_FOR_CANONICAL_SCENES',task,missing,flush=True)
            if time.monotonic()-dependency_start>10800:
                raise TimeoutError(f'Canonical scene dependency unresolved for {task}; no episodes replaced or excluded')
            dependency=Path('/data/code/FastWAM/audit_runs/static_rollout_resume_20261028_v2/jobs/global25/FAILURE.json')
            if dependency.exists() and read(dependency).get('phase')=='canonical_full':
                raise RuntimeError('Canonical scene producer failed; inspect dependency log')
            time.sleep(30)
        for i in range(n):canonical_pair(task,i)
        for method in (method,):
            if all(load_episode(task,method,i) for i in range(n)):
                print('TASK_METHOD_ALREADY_COMPLETE',task,method,flush=True);continue
            out=ROOT/'runs'/task/method;out.mkdir(parents=True,exist_ok=True)
            cfg=dict(policy_name='fastwam_policy',task_name=task,task_config='demo_clean',
                ckpt_setting=assets['checkpoint'],seed=42,instruction_type='unseen',eval_num_episodes=n,
                eval_output_dir=str(out),sim_cfg_path=str(SMOKE/'fastwam_source/configs/sim_robotwin.yaml'),
                sim_task='robotwin_uncond_3cam_384_release_1e-4',dataset_stats_path=assets['stats'],
                mixed_precision='bf16',device='cuda',action_horizon=32,replan_steps=8,num_inference_steps=10,
                sigma_shift=5.,text_cfg_scale=1.,negative_prompt='',rand_device='cpu',tiled=False,
                timing_enabled=True,skip_get_obs_within_replan=False)
            write(out/'config.json',cfg)
            env=dict(os.environ,SR_METHOD=method,SR_TASK=task,SR_OUTPUT=str(out))
            log=out/f'worker_{os.environ["ROLLOUT_ATTEMPT"]}.log'
            start=time.time()
            with log.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u','script/eval_policy.py','--config',str(out/'config.json')],
                    cwd=ROOT/'robotwin_root',env=env,stdout=f,stderr=subprocess.STDOUT)
                try:
                    while True:
                        try:code=proc.wait(timeout=30);break
                        except subprocess.TimeoutExpired:
                            progress=dict(task=task,method=method,elapsed_seconds=round(time.time()-start),
                                completed_episodes=sum(episode_path(task,method,i).exists() for i in range(n)),log=str(log))
                            write(job/'PROGRESS.json',progress);print('ROLLOUT_PROGRESS',progress,flush=True)
                            if time.time()-start>10800:raise TimeoutError('Task/method exceeded3hours')
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:proc.wait(timeout=30)
                        except subprocess.TimeoutExpired:proc.kill();proc.wait()
            write(out/f'EXIT_{os.environ["ROLLOUT_ATTEMPT"]}.json',dict(returncode=code,wall_s=time.time()-start))
            assert code==0,f'{task}/{method} failed; inspect {log}'
            rows=[load_episode(task,method,i) for i in range(n)];assert all(rows)
            write(out/'COMPLETE.json',dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),episodes=n,
                successes=sum(r['success'] for r in rows),records={str(episode_path(task,method,i)):sha(episode_path(task,method,i)) for i in range(n)}))
            print('TASK_METHOD_COMPLETE',task,method,sum(r['success'] for r in rows),n,flush=True)
    write(job/'COMPLETE.json',dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),tasks=tasks,rollouts=len(tasks)*n,method=method))
    subprocess.run([sys.executable,str(ROOT/'analyze.py'),'--method',method],check=True)

if __name__=='__main__':
    shard=int(sys.argv[1]);assert shard in range(2)
    try:main(shard)
    except BaseException as e:
        write(ROOT/'jobs'/str(shard)/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
