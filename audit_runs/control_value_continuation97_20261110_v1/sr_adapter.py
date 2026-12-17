"""Causal per-plan97/165 dynamic budgets in the original paired Compile+CUDA Graph evaluator."""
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

from common import (ROOT,PARENT,BASE,read,write,sha,episode_path,load_episode,pair_path,
                    canonical_pair,metadata,scene_id,data_folder,split)



def seed_scene(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def capture_rng():
    state = np.random.get_state()
    return dict(python=random.getstate(), numpy=[state[0], state[1].tolist(), state[2], state[3], state[4]],
                torch=torch.get_rng_state().tolist())


def restore_rng(state):
    def tuples(value):
        return tuple(tuples(item) for item in value) if isinstance(value, (list, tuple)) else value
    random.setstate(tuples(state['python']))
    values = state['numpy']
    np.random.set_state((values[0], np.array(values[1], dtype=np.uint32), values[2], values[3], values[4]))
    torch.set_rng_state(torch.tensor(state['torch'], dtype=torch.uint8))


def load_pair(index):
    return canonical_pair(os.environ['SR_TASK'], index)


def check_scene(env, instruction, seed, index, info, setup_rng, existing, model):
    from scene_state import restore_native_state
    model._sr_scene_state = restore_native_state(os.environ['SR_TASK'], env, info)
    observation = env.get_obs()
    arrays = {key: observation['observation'][key]['rgb']
              for key in ('head_camera', 'left_camera', 'right_camera')}
    arrays['proprio'] = observation['joint_action']['vector']
    hashes = {key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
              for key, value in arrays.items()}
    actors = [dict(name=actor.get_name(), p=actor.get_pose().p.tolist(), q=actor.get_pose().q.tolist())
              for actor in env.scene.get_all_actors()]
    task=os.environ['SR_TASK'];index=scene_id(index)
    if existing is None:
        assert os.environ['SR_METHOD']=='admit'
        write(pair_path(task,index),dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),episode_id=index,
            scene_seed=seed,instruction=instruction,episode_info=info,setup_rng=setup_rng,
            rollout_rng=capture_rng(),hashes=hashes,actors=actors))
        return
    assert existing['hashes'] == hashes, 'Initial observation mismatch'
    assert existing['actors'] == actors, 'Initial actor pose mismatch'
    assert existing['instruction'] == instruction and existing['scene_seed'] == seed
    restore_rng(existing['rollout_rng'])
    model._sr_router.reset_episode(os.environ['SR_TASK'], index, seed)
    model._sr_episode = index
    model._sr_plans = []
    model._sr_started = time.perf_counter()
    from fork_checks import start
    start(model,env,index)
    model._sr_data_files={}
    if os.environ['SR_METHOD']=='teacher':
        # A rerun starts from the canonical scene, replacing incomplete plan files.
        # COMPLETE is created only after the rollout and video finish successfully.
        receipt=data_folder(task,index)/'COMPLETE.json'
        if receipt.exists():receipt.unlink()
    trace = Path(os.environ['SR_OUTPUT']) / 'episodes' / f'{index:04d}.plans.jsonl'
    trace.parent.mkdir(parents=True, exist_ok=True)
    trace.write_text('')
    print('PAIRED_SCENE_VERIFIED', os.environ['SR_TASK'], os.environ['SR_METHOD'], index, seed, flush=True)


def record_episode(env, success, seed, model):
    task, method, index = os.environ['SR_TASK'], os.environ['SR_METHOD'], model._sr_episode
    pair = pair_path(task, index)
    video = Path(os.environ['SR_OUTPUT']) / f'episode{index}_randomized-false_success-{str(bool(success)).lower()}.mp4'
    plans = model._sr_plans
    assert len(plans) == model.planning_calls and len(plans) > 0
    if method=='teacher':
        write(data_folder(task,index)/'COMPLETE.json',dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),
            task=task,scene_id=index,split=split(index),plans=len(plans),files=model._sr_data_files))
    from fork_checks import finish
    fork_receipt=finish(model,env,success)
    write(episode_path(task, method, index), dict(**fork_receipt,
        manifest_sha256=sha(ROOT / 'MANIFEST.json'), parent_manifest_sha256=sha(PARENT / 'MANIFEST.json'),
        **metadata(method), task=task, episode_id=index, scene_seed=seed, success=bool(success),
        scene_state_restoration=model._sr_scene_state, runtime_files=model._sr_runtime_files,
        failure_reason='' if success else 'native_step_limit', steps=int(env.take_action_cnt),
        step_limit=int(env.step_lim), replans=int(model.planning_calls), plans=plans,
        rollout_wall_s=time.perf_counter()-model._sr_started,
        pair_path=str(pair), pair_sha256=sha(pair), video_path=str(video), video_sha256=sha(video),
        H=32, N=10, replan_steps=8, condition='demo_clean', instruction_type='unseen'))


def install(policy):
    from legacy_runtime import adapt_infer
    from temporal_router import Router
    from video_policy import PrefillGraph, PromptCache
    from model_io import counters
    assert (policy.action_horizon,policy.num_inference_steps,policy.replan_steps)==(32,10,8)
    assert policy.sigma_shift==5. and policy.seed==42
    assert policy.model.torch_dtype==torch.bfloat16
    assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name(0)
    assert torch.backends.cudnn.version()==90701
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    import torch._dynamo.config as config
    config.cache_size_limit=256;config.accumulated_cache_size_limit=1024
    method,out=os.environ['SR_METHOD'],Path(os.environ['SR_OUTPUT'])
    model=policy.model;native=model.infer_action
    model.mot._ab_selector=None;model.mot._ab_query_collector=None
    router=Router(model,method);policy._sr_router=router
    infer=adapt_infer(model,router)
    video=PrefillGraph(model.mot.prefill_video_cache_tensor)
    model.mot.prefill_video_cache_tensor=video
    model.encode_prompt=PromptCache(model.encode_prompt)
    identity=metadata(method)
    runtime=out/'runtime'/str(uuid.uuid4());runtime.mkdir(parents=True)
    write(runtime/'RUNTIME.json',dict(**identity,manifest_sha256=sha(ROOT/'MANIFEST.json'),
        torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        gpu_inventory=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),
        backend='Frozen shared33 prefix; selected97/165 continuation. At the single branch point, all97/165/300 outputs are recorded before executing the selected action.',
        policy='165 before the branch, current165 or97, then97 in both arms; counterfactual work is diagnostic overhead',video_backend='Fresh compiled video prefill each plan',
        latency_scope='Diagnostic only: infer_action includes all counterfactual suffixes and output copies at the branch point; excludes replay verification, logging, warmup and simulation. Not deployment latency.',
        predictor='none; branch index and budget fixed in COHORT/PROTOCOL before rollout'))
    policy._sr_runtime_files={str(runtime/'RUNTIME.json'):sha(runtime/'RUNTIME.json')}

    warmed={};policy._sr_plans=[]

    @functools.wraps(native)
    def call(*args,**kwargs):
        bound=inspect.signature(native).bind(*args,**kwargs);bound.apply_defaults();c=bound.arguments
        assert (c['action_horizon'],c['num_inference_steps'],c['sigma_shift'])==(32,10,5.)
        assert not c['compile_action_infer'] and c['action_prior'] is None and c['start_sigma']==1.
        assert c['seed']==42 and c['future_video_noise'] is None
        proprio=c['proprio']
        def current_proprio():
            return proprio.detach().float().cpu().numpy() if torch.is_tensor(proprio) else np.asarray(proprio)
        prompt=c['prompt'];router.prompt=prompt;policy._sr_input=c;warmup_ms=0.
        if prompt not in warmed:
            router.proprio=current_proprio()
            torch.cuda.synchronize();started=time.perf_counter();router.warming=True
            saved_rng=capture_rng();saved_cuda=torch.cuda.get_rng_state_all()
            try:infer(*args,**kwargs)
            finally:
                router.warming=False;restore_rng(saved_rng);torch.cuda.set_rng_state_all(saved_cuda)
            router.freeze();video.graph.allow_capture=False
            torch.cuda.synchronize();warmup_ms=(time.perf_counter()-started)*1000
            gate=runtime/f'gate_{hashlib.sha256(str(prompt).encode()).hexdigest()}.json'
            write(gate,dict(**router.gate,**identity,warmup_ms=warmup_ms))
            warmed[prompt]=(str(gate),sha(gate))
            print('TEMPORAL_POLICY_WARMED',method,router.gate['actual_total_calls'],round(warmup_ms),flush=True)
        from fork_checks import before as before_plan,after as after_plan
        before_plan(policy,c)
        before=counters();torch.cuda.synchronize();started=time.perf_counter()
        if method not in ('fixed97','fixed138','fixed165','random'):
            router.proprio=current_proprio()
        result=infer(*args,**kwargs)
        torch.cuda.synchronize();elapsed_ms=(time.perf_counter()-started)*1000
        assert torch.isfinite(result['action']).all() and before==counters(),'Nonfinite action or unexpected rollout compilation'
        after_plan(policy,result)
        gate,digest=warmed[prompt]
        row=dict(**identity,**router.last,planning_index=policy.planning_calls,wall_ms=elapsed_ms,
            warmup_ms=warmup_ms,warmup_gate_path=gate,warmup_gate_sha256=digest,
            action_sha256=hashlib.sha256(result['action'].float().numpy().tobytes()).hexdigest())
        policy._sr_plans.append(row)
        with (out/'episodes'/f'{policy._sr_episode:04d}.plans.jsonl').open('a') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
        return result
    model.infer_action=call

