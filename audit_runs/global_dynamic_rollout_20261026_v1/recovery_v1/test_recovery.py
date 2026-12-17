"""Exercise the patched evaluator's real loop and episode journal without a GPU."""
import ast
import os
import random
import traceback
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import run_common as common
from run_common import ROOT,SMOKE,RECOVERY
import sr_adapter as adapter

def main():
    source=(RECOVERY/'robotwin_root/script/eval_policy.py').read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='eval_policy')
    class Env:
        def __init__(self):self.experts=0;self.setups=[];self.perturb=False
        def setup_demo(self,now_ep_num,seed,is_test,**args):
            self.seed=seed;self.setups.append(seed);self.plan_success=True;self.eval_success=False
            self.take_action_cnt=0;self.step_lim=2;self.eval_video_path=None;self.render_freq=0
            self.scene=SimpleNamespace(get_all_actors=lambda:[])
        def play_once(self):
            self.experts+=1
            if self.seed==4300000:
                ns={}
                exec(compile('class Action:\n def __init__(self):\n  raise AssertionError("target_pose cannot be None for move action.")', '/test/envs/utils/action.py','exec'),ns)
                ns['Action']()
            return {'info':{'object':'test'}}
        def check_success(self):return True
        def close_env(self,**kw):pass
        def set_instruction(self,instruction):self.instruction=instruction
        def get_obs(self):
            v=(self.seed%255)+int(self.perturb)
            return {'observation':{k:{'rgb':np.full((2,2,3),v,dtype=np.uint8)} for k in ('head_camera','left_camera','right_camera')},'joint_action':{'vector':np.zeros(14)}}
    class Policy:
        def __init__(self):self.planning_calls=0
    def reset(model):model.planning_calls=0
    def step(env,model,obs):
        model.planning_calls+=1;env.take_action_cnt+=1
        env.eval_success=os.environ['SR_METHOD']!='global50_cg'
        model._sr_plans.append(dict(wall_ms=1.,warmup_ms=0.,budget=0,planning_index=model.planning_calls-1))
        video=Path(os.environ['SR_OUTPUT'])/f'episode{model._sr_episode}_randomized-false_success-{str(env.eval_success).lower()}.mp4'
        video.write_bytes(b'synthetic-test-video')
    ns=dict(np=np,os=os,Path=Path,traceback=traceback,UnStableError=type('UnStableError',(Exception,),{}),
        eval_function_decorator=lambda p,f:step if f=='eval' else reset,
        generate_episode_descriptions=lambda *a:[{'unseen':['test instruction']}])
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<patched-evaluator-test>','exec'),ns)
    args=dict(task_name='fake',policy_name='fastwam_policy',render_freq=0,clear_cache_freq=5,
              task_config='demo_clean',ckpt_setting='test')
    with tempfile.TemporaryDirectory(prefix='rollout-test-') as tmp:
        root=Path(tmp);common.ROOT=root;adapter.ROOT=root;common.RECOVERY=root;adapter.RECOVERY=root
        common.write(root/'MANIFEST.json',dict(test=True))
        from admission import expected_expert_rejection
        assert not expected_expert_rejection(ValueError('target_pose cannot be None for move action.'))
        assert not expected_expert_rejection(AssertionError('other assertion'))
        assert not expected_expert_rejection(AssertionError('target_pose cannot be None for move action.'))
        expected=[]
        for method in common.METHODS:
            out=root/'runs/fake'/method;out.mkdir(parents=True)
            os.environ.update(SR_METHOD=method,SR_TASK='fake',SR_OUTPUT=str(out))
            env=Env();model=Policy()
            end,successes=ns['eval_policy']('fake',env,dict(args),model,4300000,test_num=2,instruction_type='unseen')
            assert successes==(0 if method=='global50_cg' else 2)
            assert env.experts==(3 if method=='full_cg' else 0),'Replay must not independently admit scenes'
            rows=[common.load_episode('fake',method,i) for i in range(2)]
            paired=[r['pair_sha256'] for r in rows]
            if not expected:expected=paired
            assert expected==paired
            # A fully completed task resumes without evaluating any actions or scenes.
            env=Env();ns['eval_policy']('fake',env,dict(args),Policy(),4300000,test_num=2,instruction_type='unseen')
            assert not env.setups
        # Partial-episode recovery retains the canonical seed and cannot hide a mismatch.
        method='dynamic_003';common.episode_path('fake',method,1).unlink()
        env=Env();env.perturb=True
        try:ns['eval_policy']('fake',env,dict(args),Policy(),4300000,test_num=2,instruction_type='unseen')
        except AssertionError as e:assert 'observation mismatch' in str(e)
        else:raise AssertionError('Changed scene was accepted')
        env=Env();ns['eval_policy']('fake',env,dict(args),Policy(),4300000,test_num=2,instruction_type='unseen')
        assert env.experts==0 and env.setups==[4300002]
        assert common.load_episode('fake',method,1)['pair_sha256']==expected[1]
    common.ROOT=ROOT;adapter.ROOT=ROOT;common.RECOVERY=RECOVERY;adapter.RECOVERY=RECOVERY
    common.write(RECOVERY/'LOCAL_VALIDATION.json',dict(passed=True,checks=[
        'Known expert null-grasp assertion logged and skipped before any policy action',
        'Real patched native eval loop: full admission and three paired replay methods',
        'Native unsuccessful step-limit episodes counted in denominator',
        'Exact shared scene hashes and instructions across methods',
        'Completed episodes resume without new inference',
        'Partial episode resumes canonical scene without expert reselection',
        'Changed initial observation rejected before execution']))
    print('ROLLOUT_CPU_GATES_PASSED')

if __name__=='__main__':main()
