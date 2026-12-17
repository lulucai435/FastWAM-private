"""Frozen global ACS bank and predictor, connected to actual closed-loop actions."""
import functools
import hashlib
import inspect
import os
import random
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from run_common import ROOT,RECOVERY,DYNAMIC,BASE,read,write,sha,episode_path,load_episode

def seed_scene(seed=42):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)

def capture_rng():
    s=np.random.get_state()
    return dict(python=random.getstate(),numpy=[s[0],s[1].tolist(),s[2],s[3],s[4]],torch=torch.get_rng_state().tolist())

def restore_rng(s):
    def tuples(v):return tuple(tuples(x) for x in v) if isinstance(v,(list,tuple)) else v
    random.setstate(tuples(s['python']));n=s['numpy']
    np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(torch.tensor(s['torch'],dtype=torch.uint8))

def load_pair(index):
    p=ROOT/'pairs'/os.environ['SR_TASK']/f'{index:04d}.json'
    if p.exists():
        r=read(p);assert r['manifest_sha256']==sha(ROOT/'MANIFEST.json');return r
    assert os.environ['SR_METHOD']=='full_cg',f'Missing canonical scene: {p}'
    return None

def check_scene(env,instruction,seed,index,info,setup_rng,existing,model):
    from scene_state import restore_native_state
    model._sr_scene_state=restore_native_state(os.environ['SR_TASK'],env,info)
    obs=env.get_obs()
    arrays={k:obs['observation'][k]['rgb'] for k in ('head_camera','left_camera','right_camera')}
    arrays['proprio']=obs['joint_action']['vector']
    hashes={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in arrays.items()}
    actors=[dict(name=a.get_name(),p=a.get_pose().p.tolist(),q=a.get_pose().q.tolist()) for a in env.scene.get_all_actors()]
    p=ROOT/'pairs'/os.environ['SR_TASK']/f'{index:04d}.json'
    if existing:
        assert existing['hashes']==hashes,'Initial observation mismatch'
        assert existing['actors']==actors,'Initial actor pose mismatch'
        assert existing['instruction']==instruction and existing['scene_seed']==seed
        restore_rng(existing['rollout_rng'])
    else:
        write(p,dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),pairing_base_manifest_sha256=sha(ROOT/'recovery_v2/MANIFEST.json'),admission_amendment_sha256=sha(RECOVERY/'MANIFEST.json'),episode_id=index,scene_seed=seed,
            instruction=instruction,episode_info=info,setup_rng=setup_rng,rollout_rng=capture_rng(),hashes=hashes,actors=actors))
    model._sr_episode=index;model._sr_plans=[];model._sr_started=time.perf_counter()
    trace=Path(os.environ['SR_OUTPUT'])/'episodes'/f'{index:04d}.plans.jsonl'
    trace.parent.mkdir(parents=True,exist_ok=True);trace.write_text('')
    print('PAIRED_SCENE_VERIFIED',os.environ['SR_TASK'],os.environ['SR_METHOD'],index,seed,flush=True)

def record_episode(env,success,seed,model):
    task=os.environ['SR_TASK'];method=os.environ['SR_METHOD'];i=model._sr_episode
    pair=ROOT/'pairs'/task/f'{i:04d}.json'
    video=Path(os.environ['SR_OUTPUT'])/f'episode{i}_randomized-false_success-{str(bool(success)).lower()}.mp4'
    plans=model._sr_plans
    assert len(plans)==model.planning_calls and len(plans)>0
    write(episode_path(task,method,i),dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),recovery_manifest_sha256=sha(RECOVERY/'MANIFEST.json'),
        task=task,method=method,episode_id=i,scene_seed=seed,success=bool(success),
        scene_state_restoration=model._sr_scene_state,
        failure_reason='' if success else 'native_step_limit',steps=int(env.take_action_cnt),
        step_limit=int(env.step_lim),replans=int(model.planning_calls),plans=plans,
        rollout_wall_s=time.perf_counter()-model._sr_started,
        pair_path=str(pair),pair_sha256=sha(pair),video_path=str(video),video_sha256=sha(video),
        H=32,N=10,replan_steps=8,condition='demo_clean',instruction_type='unseen'))

def install(policy):
    from runtime import ActionLoop,GraphLoop,adapt_infer
    from online_runtime import OnlineRouter
    from risk_selector import Selector
    from video_policy import PrefillGraph,PromptCache
    from model_io import counters
    assert (policy.action_horizon,policy.num_inference_steps,policy.replan_steps)==(32,10,8)
    assert policy.sigma_shift==5. and policy.seed==42
    assert policy.model.torch_dtype==torch.bfloat16
    assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name(0)
    assert torch.backends.cudnn.version()==90701
    torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    import torch._dynamo.config as dc
    dc.cache_size_limit=256;dc.accumulated_cache_size_limit=1024
    method=os.environ['SR_METHOD'];out=Path(os.environ['SR_OUTPUT'])
    model=policy.model;model.mot._ab_selector=None;model.mot._ab_query_collector=None
    native=model.infer_action;plans=read(DYNAMIC/'SCHEDULES.json')['budgets']
    dynamic=method.startswith('dynamic_')
    selector=Selector(read(DYNAMIC/'selector/SELECTOR.json'))
    if dynamic:
        loop=OnlineRouter(model,plans,selector);loop.tolerance=.003 if method=='dynamic_003' else .005
    else:
        loop=GraphLoop(ActionLoop(model,mask=plans['50']['mask'] if method=='global50_cg' else None,compiled=True))
    infer=adapt_infer(model,loop)
    video=PrefillGraph(model.mot.prefill_video_cache_tensor);model.mot.prefill_video_cache_tensor=video
    model.encode_prompt=PromptCache(model.encode_prompt)
    warmed=set();policy._sr_plans=[]
    write(out/'RUNTIME.json',dict(method=method,torch=torch.__version__,cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),gpu_inventory=subprocess.check_output([
        'nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),
        schedules_sha256=sha(DYNAMIC/'SCHEDULES.json'),selector_sha256=sha(DYNAMIC/'selector/SELECTOR.json'),
        model_latency_scope='infer_action through CPU action return, includes online probe/decision/graph copies; excludes preprocessing, setup and warmup',
        rollout_scope='Includes simulator/observations/video/preprocessing/warmup, separately record warmup cost'))

    @functools.wraps(native)
    def call(*args,**kwargs):
        cfg=inspect.signature(native).bind(*args,**kwargs);cfg.apply_defaults();cfg=cfg.arguments
        assert cfg['action_horizon']==32 and cfg['num_inference_steps']==10
        assert cfg['sigma_shift']==5. and not cfg['compile_action_infer']
        assert cfg['action_prior'] is None and cfg['start_sigma']==1. and cfg['seed']==42
        assert cfg['future_video_noise'] is None
        prompt=cfg['prompt'];warmup_ms=0.
        if prompt not in warmed:
            torch.cuda.synchronize();start=time.perf_counter()
            if dynamic:
                for b in sorted(loop.suffixes):
                    loop.force_budget=b
                    a=infer(*args,**kwargs)['action'].clone()
                    assert torch.isfinite(a).all() and torch.equal(a,infer(*args,**kwargs)['action'])
                loop.force_budget=None;loop.freeze()
            else:
                a=infer(*args,**kwargs)['action'].clone()
                assert torch.isfinite(a).all() and torch.equal(a,infer(*args,**kwargs)['action'])
                loop.allow_capture=False
            video.graph.allow_capture=False
            torch.cuda.synchronize();warmup_ms=(time.perf_counter()-start)*1000
            warmed.add(prompt)
            print('POLICY_WARMED',method,len(warmed),round(warmup_ms),flush=True)
        before=counters();torch.cuda.synchronize();start=time.perf_counter()
        result=infer(*args,**kwargs)
        torch.cuda.synchronize();ms=(time.perf_counter()-start)*1000
        assert torch.isfinite(result['action']).all() and before==counters(),'Nonfinite action or compile during rollout'
        b=int(loop.last_budget) if dynamic else (50 if method=='global50_cg' else 0)
        row=dict(planning_index=policy.planning_calls,wall_ms=ms,warmup_ms=warmup_ms,budget=b,
            layer_calls=300-plans[str(b)]['skipped'],
            action_sha256=hashlib.sha256(result['action'].float().numpy().tobytes()).hexdigest())
        if dynamic:
            row.update(features=loop.last_features.tolist(),predicted_rmse=selector.risks(loop.last_features)[0].tolist(),
                tolerance=loop.tolerance)
        policy._sr_plans.append(row)
        path=out/'episodes'/f'{policy._sr_episode:04d}.plans.jsonl'
        with path.open('a') as f:f.write(__import__('json').dumps(row,allow_nan=False)+'\n')
        return result
    model.infer_action=call
