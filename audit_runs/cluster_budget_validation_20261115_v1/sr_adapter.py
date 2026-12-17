"""Fresh paired scenes with a frozen, causal per-plan ACS budget selector."""
import functools
import hashlib
import inspect
import json
import os
import random
import subprocess
import time
import uuid
from pathlib import Path
import numpy as np
import torch
from common import (ROOT, read, write, sha, case, metadata, pair_path,
                    episode_path, canonical_pair, canonical_scene_id, load_episode)


def seed_scene(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def capture_rng():
    s=np.random.get_state()
    return dict(python=random.getstate(),numpy=[s[0],s[1].tolist(),s[2],s[3],s[4]],torch=torch.get_rng_state().tolist())


def restore_rng(state):
    def tuples(v):return tuple(tuples(x) for x in v) if isinstance(v,(list,tuple)) else v
    random.setstate(tuples(state['python']));v=state['numpy']
    np.random.set_state((v[0],np.array(v[1],dtype=np.uint32),v[2],v[3],v[4]))
    torch.set_rng_state(torch.tensor(state['torch'],dtype=torch.uint8))


def load_pair(index):return canonical_pair(os.environ['SR_TASK'],index)


def array(x):
    return x.detach().float().cpu().numpy().copy() if torch.is_tensor(x) else np.asarray(x).copy()


def check_scene(env,instruction,seed,index,info,setup_rng,existing,model):
    from scene_state import restore_native_state
    task=os.environ['SR_TASK'];scene=canonical_scene_id(index)
    model._sr_scene_state=restore_native_state(task,env,info)
    obs=env.get_obs()
    arrays={key:obs['observation'][key]['rgb'] for key in ('head_camera','left_camera','right_camera')}
    arrays['proprio']=obs['joint_action']['vector']
    hashes={key:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for key,v in arrays.items()}
    actors=[dict(name=a.get_name(),p=a.get_pose().p.tolist(),q=a.get_pose().q.tolist()) for a in env.scene.get_all_actors()]
    if existing is None:
        assert os.environ['SR_METHOD']=='admit'
        write(pair_path(task,scene),dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),episode_id=scene,
              scene_seed=seed,instruction=instruction,episode_info=info,setup_rng=setup_rng,
              rollout_rng=capture_rng(),hashes=hashes,actors=actors))
        print('NEW_SCENE_ADMITTED',task,scene,seed,flush=True)
        return
    assert existing['hashes']==hashes and existing['actors']==actors,'Canonical observation or actor mismatch'
    assert existing['instruction']==instruction and existing['scene_seed']==seed
    restore_rng(existing['rollout_rng'])
    frozen_case=case(task,index)
    runtime_case=dict(frozen_case,scene_seed=seed)
    model._sr_router.reset(runtime_case)
    model._sr_episode=index;model._sr_case=frozen_case;model._sr_plans=[]
    model._sr_started=time.perf_counter()
    trace=Path(os.environ['SR_OUTPUT'])/'episodes'/f'{index:04d}.plans.jsonl'
    trace.parent.mkdir(parents=True,exist_ok=True);trace.write_text('')
    write(ROOT/'jobs/CURRENT_CASE.json',dict(task=task,case=frozen_case,scene_seed=seed,phase='rollout'))
    print('CLUSTER_CASE_START',task,index,'scene',scene,'seed',seed,frozen_case['controller'],flush=True)


def record_episode(env,success,seed,model):
    task,index=os.environ['SR_TASK'],model._sr_episode;c=model._sr_case
    out=Path(os.environ['SR_OUTPUT']);pair=pair_path(task,c['scene_id'])
    video=out/f'episode{index}_randomized-false_success-{str(bool(success)).lower()}.mp4'
    plans=model._sr_plans
    assert len(plans)==model.planning_calls and plans
    budgets=[p['budget'] for p in plans]
    record=dict(**metadata(c['controller']),manifest_sha256=sha(ROOT/'MANIFEST.json'),
        task=task,method=c['controller'],episode_id=index,canonical_scene_id=c['scene_id'],case=c,scene_seed=seed,
        success=bool(success),scene_state_restoration=model._sr_scene_state,runtime_files=model._sr_runtime_files,
        failure_reason='' if success else 'native_step_limit',steps=int(env.take_action_cnt),step_limit=int(env.step_lim),
        replans=len(plans),plans=plans,total_layer_calls=sum(budgets),mean_layer_calls=sum(budgets)/len(budgets),
        high_plans=budgets.count(165),total_planning_ms=sum(p['wall_ms'] for p in plans),
        diagnostic_io_ms=sum(p['diagnostic_io_ms'] for p in plans),rollout_wall_s=time.perf_counter()-model._sr_started,
        pair_path=str(pair),pair_sha256=sha(pair),video_path=str(video),video_sha256=sha(video),
        H=32,N=10,replan_steps=8,diagnostic_io_in_rollout_wall=True,
        source_scene_manifest_sha256=sha(ROOT/'SCENES_COMPLETE.json'))
    write(episode_path(task,'search',index),record)
    from analyze import analyze
    analyze()
    print('CLUSTER_CASE_COMPLETE',task,index,c['controller'],'scene',c['scene_id'],
          'success',success,'high',record['high_plans'],'plans',len(plans),'calls',record['total_layer_calls'],flush=True)


def install(policy):
    from legacy_runtime import adapt_infer
    from runtime_router import Router
    from video_policy import PromptCache
    from model_io import counters
    assert (policy.action_horizon,policy.num_inference_steps,policy.replan_steps)==(32,10,8)
    assert policy.sigma_shift==5. and policy.seed==42 and policy.model.torch_dtype==torch.bfloat16
    assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name(0)
    assert torch.backends.cudnn.version()==90701
    torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=policy.model;native=model.infer_action
    model.mot._ab_selector=None;model.mot._ab_query_collector=None
    router=Router(model);policy._sr_router=router;infer=adapt_infer(model,router)
    model.encode_prompt=PromptCache(model.encode_prompt)
    out=Path(os.environ['SR_OUTPUT']);runtime=out/'runtime'/str(uuid.uuid4());runtime.mkdir(parents=True)
    write(runtime/'RUNTIME.json',dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),
        torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        gpu_inventory=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),
        backend='Same eager ACS action code for all5 arms; first30 shared, choose97/165, one continuation',
        video_backend='Native current observation prefill once; QKV observed only for cluster arm or warmup',
        latency_scope='infer_action through CPU action return, includes signal capture/readout/CPU decision; excludes warmup, simulator and diagnostic serialization',
        gate_model_sha256=sha(ROOT/'TRAINED_GATE.npz'),gate_metadata_sha256=sha(ROOT/'TRAINED_GATE.json'),
        scope='Predeclared freshscene pilot; no new-label fitting; only six new scenes'))
    policy._sr_runtime_files={str(runtime/'RUNTIME.json'):sha(runtime/'RUNTIME.json'),
                             str(ROOT/'TRAINED_GATE.npz'):sha(ROOT/'TRAINED_GATE.npz'),
                             str(ROOT/'TRAINED_GATE.json'):sha(ROOT/'TRAINED_GATE.json')}
    warmed={};policy._sr_plans=[]

    @functools.wraps(native)
    def call(*args,**kwargs):
        bound=inspect.signature(native).bind(*args,**kwargs);bound.apply_defaults();c=bound.arguments
        assert (c['action_horizon'],c['num_inference_steps'],c['sigma_shift'])==(32,10,5.)
        assert not c['compile_action_infer'] and c['action_prior'] is None and c['start_sigma']==1.
        assert c['seed']==42 and c['future_video_noise'] is None
        prompt=c['prompt'];warmup_ms=0.
        if prompt not in warmed:
            torch.cuda.synchronize();started=time.perf_counter();router.warming=True
            saved=capture_rng();saved_cuda=torch.cuda.get_rng_state_all()
            try:infer(*args,**kwargs)
            finally:
                router.warming=False;restore_rng(saved);torch.cuda.set_rng_state_all(saved_cuda)
            torch.cuda.synchronize();warmup_ms=(time.perf_counter()-started)*1000
            assert router.gate['passed']
            path=runtime/f'gate_{hashlib.sha256(str(prompt).encode()).hexdigest()}.json'
            write(path,dict(**router.gate,warmup_ms=warmup_ms));warmed[prompt]=(str(path),sha(path))
            print('CLUSTER_POLICY_WARMED',router.gate,round(warmup_ms),flush=True)
        assert router.plan_index==policy.planning_calls
        before=counters();torch.cuda.synchronize();started=time.perf_counter()
        result=infer(*args,**kwargs)
        torch.cuda.synchronize();elapsed=(time.perf_counter()-started)*1000
        assert torch.isfinite(result['action']).all() and before==counters()
        diagnostic_start=time.perf_counter()
        action=array(result['action']);image=array(c['input_image']);proprio=array(c['proprio'])
        i=policy.planning_calls;spec=policy._sr_case
        action_hash=hashlib.sha256(action.tobytes()).hexdigest()
        input_hash=hashlib.sha256(image.tobytes()+proprio.tobytes()+str(prompt).encode()).hexdigest()
        warm_path,warm_sha=warmed[prompt]
        row=dict(router.last)
        row.update(controller=spec['controller'],planning_index=i,wall_ms=elapsed,warmup_ms=warmup_ms,
                   warmup_gate_path=warm_path,warmup_gate_sha256=warm_sha,action_sha256=action_hash,
                   input_sha256=input_hash,action=action.tolist(),proprio=proprio.tolist())
        # Preserve every causal input for later paired intervention checks; no extra forward.
        path=out/'inputs'/f'{policy._sr_episode:04d}'/f'{i:04d}.npz';path.parent.mkdir(parents=True,exist_ok=True)
        extra={}
        features=getattr(router,'last_features',None)
        if features is not None:extra['cluster_features']=np.asarray(features,dtype=np.float64)
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as stream:
            np.savez_compressed(stream,input_image=image,proprio=proprio,action=action,prompt=str(prompt),seed=42,**extra)
        tmp.replace(path)
        row.update(inputs_path=str(path),inputs_sha256=sha(path),
                   input_dtypes={k:str(c[k].dtype) for k in ('input_image','proprio')},
                   diagnostic_io_ms=(time.perf_counter()-diagnostic_start)*1000)
        policy._sr_plans.append(row)
        with (out/'episodes'/f'{policy._sr_episode:04d}.plans.jsonl').open('a') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
        return result
    model.infer_action=call
