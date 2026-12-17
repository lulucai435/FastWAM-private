import os,signal,subprocess,sys,time,traceback
from common import ROOT,BASE,SMOKE,read,write,sha,protocol,selected_cases,load_episode,verify

def run_child(argv,cwd,env,log,phase,timeout=24000):
 with log.open('a') as stream:
  child=subprocess.Popen(argv,cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
  started=time.monotonic()
  try:
   while True:
    write(ROOT/'jobs/PROGRESS.json',dict(phase=phase,child_pid=child.pid,elapsed_s=round(time.monotonic()-started),log=str(log)))
    try:code=child.wait(timeout=30);break
    except subprocess.TimeoutExpired:
     if time.monotonic()-started>timeout:raise TimeoutError(phase)
   assert code==0,f'{phase}: worker exit {code}; see {log}'
  finally:
   if child.poll() is None:
    os.killpg(child.pid,signal.SIGTERM)
    try:child.wait(timeout=20)
    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()

def main():
 verify();assets=read(BASE/'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin'];attempt=os.environ['ROLLOUT_ATTEMPT']
 for phase in ['controls','scan','interventions']:
  if phase=='scan':
   if not (ROOT/'SELECTION_COMPLETE.json').exists():
    run_child([sys.executable,'-u',str(ROOT/'scan.py')],ROOT,os.environ.copy(),ROOT/'jobs'/attempt/'scan.log',phase)
   continue
  rows=selected_cases('hanging_mug',phase);assert rows
  if all(load_episode('hanging_mug','search',c['case_id']) is not None for c in rows):continue
  out=ROOT/'runs/hanging_mug/search';out.mkdir(parents=True,exist_ok=True)
  cfg=dict(policy_name='fastwam_policy',task_name='hanging_mug',task_config='demo_clean',ckpt_setting=assets['checkpoint'],seed=42,instruction_type='unseen',eval_num_episodes=len(rows),eval_output_dir=str(out),sim_cfg_path=str(SMOKE/'fastwam_source/configs/sim_robotwin.yaml'),sim_task='robotwin_uncond_3cam_384_release_1e-4',dataset_stats_path=assets['stats'],mixed_precision='bf16',device='cuda',action_horizon=32,replan_steps=8,num_inference_steps=10,sigma_shift=5.,text_cfg_scale=1.,negative_prompt='',rand_device='cpu',tiled=False,timing_enabled=True,skip_get_obs_within_replan=False)
  config=out/f'config_{phase}.json'
  if config.exists():assert read(config)==cfg
  else:write(config,cfg)
  env=dict(os.environ,SR_TASK='hanging_mug',SR_METHOD='search',SR_CASE_PHASE=phase,SR_OUTPUT=str(out))
  run_child([sys.executable,'-u','script/eval_policy.py','--config',str(config)],ROOT/'robotwin_root',env,ROOT/'jobs'/attempt/f'{phase}.log',phase)
  for c in rows:assert load_episode('hanging_mug','search',c['case_id']) is not None
  write(ROOT/'jobs'/f'{phase.upper()}_COMPLETE.json',dict(status='complete',count=len(rows)))
 from analyze import analyze
 result=analyze();assert result['completed']==result['declared']==24
 write(ROOT/'jobs/COMPLETE.json',dict(status='complete',rollouts=24,result_sha256=sha(ROOT/'results/RESULTS.json')))

def terminate(signum,frame):raise RuntimeError(f'Signal {signum}')
if __name__=='__main__':
 signal.signal(signal.SIGTERM,terminate)
 try:main()
 except BaseException as e:write(ROOT/'jobs/FAILURE.json',dict(attempt=os.environ.get('ROLLOUT_ATTEMPT'),error=repr(e),traceback=traceback.format_exc()));raise
