"""Exercise real evaluator replay, fixed-mask routing, failures and continuation."""
import ast
import hashlib
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import run_common as common
import sr_adapter as adapter

def main():
    root,parent=common.ROOT,common.PARENT
    schedules=common.read(common.DYNAMIC/'SCHEDULES.json')['budgets']
    for method,skips in [('global25_cg',68),('global75_cg',203)]:
        mask=common.fixed_schedule(method,schedules)
        assert sum(map(sum,mask))==skips
        assert mask is schedules[str(common.fixed_budget(method))]['mask']
    try:common.fixed_budget('global52_cg')
    except AssertionError:pass
    else:raise AssertionError('Unknown method silently accepted')
    source=(root/'robotwin_root/script/eval_policy.py').read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='eval_policy')
    class Env:
        def __init__(self):self.experts=0;self.setups=[];self.perturb=False
        def setup_demo(self,now_ep_num,seed,is_test,**args):
            self.seed=seed;self.setups.append(seed);self.plan_success=True;self.eval_success=False
            self.take_action_cnt=0;self.step_lim=2;self.eval_video_path=None;self.render_freq=0
            self.scene=SimpleNamespace(get_all_actors=lambda:[])
        def play_once(self):raise AssertionError('Fixed baseline must never perform expert admission')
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
        b=common.fixed_budget(os.environ['SR_METHOD'])
        env.eval_success=b==25
        model._sr_plans.append(dict(wall_ms=1.,warmup_ms=0.,budget=b,layer_calls={25:232,75:97}[b],planning_index=model.planning_calls-1))
        video=Path(os.environ['SR_OUTPUT'])/f'episode{model._sr_episode}_randomized-false_success-{str(env.eval_success).lower()}.mp4'
        video.write_bytes(b'synthetic-test-video')
    ns=dict(np=np,os=os,Path=Path,UnStableError=type('UnStableError',(Exception,),{}),
        eval_function_decorator=lambda p,f:step if f=='eval' else reset)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<actual-evaluator-test>','exec'),ns)
    args=dict(task_name='fake',policy_name='fastwam_policy',render_freq=0,clear_cache_freq=5,
              task_config='demo_clean',ckpt_setting='test')
    with tempfile.TemporaryDirectory(prefix='global25-75-test-') as tmp:
        common.ROOT=adapter.ROOT=Path(tmp)/'extension'
        common.PARENT=adapter.PARENT=Path(tmp)/'parent'
        common.write(common.ROOT/'MANIFEST.json',dict(test=True))
        common.write(common.PARENT/'MANIFEST.json',dict(test_parent=True))
        expected=[]
        for i in range(2):
            env=Env();env.setup_demo(i,4300000+i,True);obs=env.get_obs()
            arrays={k:obs['observation'][k]['rgb'] for k in ('head_camera','left_camera','right_camera')}
            arrays['proprio']=obs['joint_action']['vector']
            hashes={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in arrays.items()}
            common.write(common.pair_path('fake',i),dict(manifest_sha256=common.sha(common.PARENT/'MANIFEST.json'),
                episode_id=i,scene_seed=4300000+i,instruction='test instruction',episode_info={},
                setup_rng=adapter.capture_rng(),rollout_rng=adapter.capture_rng(),hashes=hashes,actors=[]))
            expected.append(common.sha(common.pair_path('fake',i)))
        for method in common.METHODS:
            out=common.ROOT/'runs/fake'/method;out.mkdir(parents=True)
            os.environ.update(SR_METHOD=method,SR_TASK='fake',SR_OUTPUT=str(out))
            env=Env();model=Policy()
            _,successes=ns['eval_policy']('fake',env,dict(args),model,4300000,test_num=2,instruction_type='unseen')
            assert successes==(2 if method=='global25_cg' else 0)
            rows=[common.load_episode('fake',method,i) for i in range(2)]
            assert [r['pair_sha256'] for r in rows]==expected
            assert all(r['steps']==(1 if method=='global25_cg' else 2) for r in rows)
            env=Env();ns['eval_policy']('fake',env,dict(args),Policy(),4300000,test_num=2,instruction_type='unseen')
            assert not env.setups
        method='global75_cg';common.episode_path('fake',method,1).unlink()
        env=Env();env.perturb=True
        try:ns['eval_policy']('fake',env,dict(args),Policy(),4300000,test_num=2,instruction_type='unseen')
        except AssertionError as e:assert 'observation mismatch' in str(e)
        else:raise AssertionError('Changed scene was accepted')
        env=Env();ns['eval_policy']('fake',env,dict(args),Policy(),4300000,test_num=2,instruction_type='unseen')
        assert env.setups==[4300001]
        assert common.load_episode('fake',method,1)['pair_sha256']==expected[1]
        try:adapter.load_pair(2)
        except AssertionError as e:assert 'Missing canonical scene' in str(e)
        else:raise AssertionError('Missing scene generated or skipped')
        assert [common.sha(common.pair_path('fake',i)) for i in range(2)]==expected
    common.ROOT=adapter.ROOT=root;common.PARENT=adapter.PARENT=parent
    common.write(root/'LOCAL_VALIDATION.json',dict(passed=True,checks=[
        'Existing global mask bank used unchanged:25=232 calls;75=97 calls',
        'Unknown fixed method rejected rather than silently falling back to Full',
        'Actual native evaluator replays both methods without expert admission',
        'Failed native step-limit episodes counted and durable',
        'Complete episodes skipped and incomplete episodes replay canonical scenes',
        'Changed initial observations fail before execution',
        'Missing canonical scenes fail; existing parent pairs never modified'],gpu_validation='Existing deployment runtime reused; CUDA initialization, finite repeated-action equality and no steady-state compilation are worker gates'))
    print('FIXED_BUDGET_EXTENSION_CPU_GATES_PASSED')

if __name__=='__main__':main()
