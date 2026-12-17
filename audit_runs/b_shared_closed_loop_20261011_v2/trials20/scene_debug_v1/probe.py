"""Environment-only causal probe. No policy inference, writes only debug output."""
import argparse,copy,json,os,sys,traceback
from pathlib import Path
BASE=Path('/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2');T=BASE/'trials20';OUT=T/'scene_debug_v1'
ROOT=BASE/'robotwin_source/third_party/RoboTwin'
os.chdir(ROOT);sys.path.extend([str(ROOT),str(ROOT/'policy'),str(ROOT/'description/utils')])
import yaml,numpy as np,torch
from envs import CONFIGS_PATH
from envs._base_task import Base_Task
from envs.dump_bin_bigbin import dump_bin_bigbin
from episode_journal import restore_rng
from ab_runtime import tensor_hash
from generate_episode_instructions import generate_episode_descriptions
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('debug_eval',ROOT/'script/eval_policy.py');mod=module_from_spec(spec);spec.loader.exec_module(mod)
p=argparse.ArgumentParser();p.add_argument('--prior-calls',type=int,required=True);p.add_argument('--label',required=True);a=p.parse_args()
canonical=json.loads((T/'pairs/standard/robotwin/dump_bin_bigbin/demo_randomized/0000.json').read_text())
args=yaml.safe_load((ROOT/'task_config/demo_randomized.yml').read_text());args.update(task_name='dump_bin_bigbin',task_config='demo_randomized',ckpt_setting='environment-only-diagnostic',policy_name='fastwam_policy',eval_mode=True)
emb=yaml.safe_load((Path(CONFIGS_PATH)/'_embodiment_config.yml').read_text());cams=yaml.safe_load((Path(CONFIGS_PATH)/'_camera_config.yml').read_text());kind=args['embodiment'][0]
args['left_robot_file']=args['right_robot_file']=emb[kind]['file_path'];args['dual_arm_embodied']=True
args['left_embodiment_config']=mod.get_embodiment_config(args['left_robot_file']);args['right_embodiment_config']=mod.get_embodiment_config(args['right_robot_file'])
args['head_camera_h']=cams[args['camera']['head_camera_type']]['h'];args['head_camera_w']=cams[args['camera']['head_camera_type']]['w']
# Change only the process-local default-list history, not source, seed, RNG or scene config.
defaults=Base_Task.get_cluttered_table.__defaults__
before=copy.deepcopy(defaults)
for _ in range(a.prior_calls):
 defaults[1][0]+=0.3;defaults[1][1]+=0.3
record={'label':a.label,'prior_calls':a.prior_calls,'seed':canonical['scene_seed'],'default_initial':before,'default_before_setup':copy.deepcopy(defaults)}
env=dump_bin_bigbin();env.suc=0;env.test_num=0
restore_rng(canonical['setup_rng'])
try:
 env.setup_demo(now_ep_num=0,seed=canonical['scene_seed'],is_test=True,**args)
 record['setup_ok']=True
 descriptions=generate_episode_descriptions('dump_bin_bigbin',[canonical['episode_info']],20)
 instruction=np.random.choice(descriptions[0]['unseen']);record['instruction_match']=instruction==canonical['instruction']
 env.set_instruction(instruction=canonical['instruction'])
 obs=env.get_obs();hashes={k:tensor_hash(obs['observation'][k]['rgb']) for k in ('head_camera','left_camera','right_camera')};hashes['joint_state']=tensor_hash(obs['joint_action']['vector'])
 actors=[{'name':e.get_name(),'p':e.get_pose().p.tolist(),'q':e.get_pose().q.tolist()} for e in env.scene.get_all_actors()]
 record.update(observation_hashes=hashes,observation_match=hashes==canonical['observation_hashes'],actors_match=actors==canonical['actors'],actors=actors)
except Exception as e:
 record.update(setup_ok=False,error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc())
 record['actors']=[{'name':e.get_name(),'p':e.get_pose().p.tolist(),'q':e.get_pose().q.tolist()} for e in env.scene.get_all_actors()] if hasattr(env,'scene') else []
finally:
 record['default_after_setup']=copy.deepcopy(defaults)
 (OUT/(a.label+'.json')).write_text(json.dumps(record,indent=2)+'\n');print(json.dumps({k:v for k,v in record.items() if k not in ('actors','traceback') }),flush=True)
 try:env.close_env()
 except Exception:pass
