"""Reconstruct a canonical RoboTwin episode, dispatch one ACS graph, and record native SR."""
import functools
import hashlib
import inspect
import json
import os
import random
import subprocess
import time
from pathlib import Path
from uuid import uuid4
import numpy as np
import torch
from common import (BANK_FILE, ROOT, ROUTES, SOURCE, bank, cases, fixed_budget, outdir,
                    pair_path, sha, source_manifest, write)


def seed_scene(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def capture_rng():
    value = np.random.get_state()
    return dict(python=random.getstate(), numpy=[value[0], value[1].tolist(), *value[2:]],
                torch=torch.get_rng_state().tolist())


def restore_rng(state):
    def tuples(value):
        return tuple(tuples(x) for x in value) if isinstance(value, (list, tuple)) else value
    random.setstate(tuples(state['python']))
    vec = state['numpy']
    np.random.set_state((vec[0], np.asarray(vec[1], dtype=np.uint32), *vec[2:]))
    torch.set_rng_state(torch.tensor(state['torch'], dtype=torch.uint8))


def ordered(items):
    def digest(value):
        raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
        return hashlib.sha256(raw.encode()).hexdigest()
    return sorted(items, key=digest)


def check_scene(env, instruction, seed, index, info, existing, policy):
    from cohort import restore_native_state
    task, arm = os.environ['SR_TASK'], os.environ['SR_ARM']
    spec = cases(task)[index]
    assert (existing['task'],existing['episode_id'],existing['instruction'],existing['scene_seed']) == (
        task,index,instruction,seed)
    restored = restore_native_state(task,env,info)
    obs = env.get_obs()
    arrays = {k:obs['observation'][k]['rgb'] for k in ('head_camera','left_camera','right_camera')}
    arrays['proprio'] = obs['joint_action']['vector']
    hashes = {k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in arrays.items()}
    assert hashes == existing['hashes'], 'Canonical camera/proprio mismatch'
    actors, articulations = [], []
    for actor in env.scene.get_all_actors():
        pose = actor.get_pose()
        actors.append(dict(name=actor.get_name(),p=pose.p.tolist(),q=pose.q.tolist()))
    for actor in env.scene.get_all_articulations():
        pose = actor.get_root_pose()
        articulations.append(dict(name=actor.get_name(),p=pose.p.tolist(),q=pose.q.tolist(),
                                  qpos=actor.get_qpos().tolist(),qvel=actor.get_qvel().tolist()))
    assert dict(actors=ordered(actors),articulations=ordered(articulations),
                native_success_setup=restored) == existing['initial_state'], 'Canonical physical state mismatch'
    restore_rng(existing['rollout_rng'])
    policy._sr_router.reset()
    policy._sr_case = spec
    policy._sr_plans = []
    policy._sr_snapshot = None
    policy._sr_prompt = None
    policy._sr_pair_hash = sha(pair_path(task,index))
    policy._sr_pair = existing
    if arm == 'stage_budget':
        from stage.joint_stage import JointStageObserver, JointPhaseController
        policy._sr_observer = JointStageObserver(task)
        policy._sr_controller = JointPhaseController('stage_budget')
    write(outdir(arm,task)/'CURRENT_CASE.json',dict(arm=arm,task=task,scene=index,seed=seed,
                                                  attempt=os.environ['ROLLOUT_ATTEMPT']))
    policy._sr_started = time.perf_counter()


def record_episode(env, success, seed, policy):
    arm, task = os.environ['SR_ARM'], os.environ['SR_TASK']
    index = policy._sr_case['scene_id']
    pair = pair_path(task,index)
    assert policy._sr_pair_hash == sha(pair)
    plans = policy._sr_plans
    assert plans and len(plans) == policy.planning_calls == policy._sr_router.index
    assert policy._sr_router.pending is None
    if not success:
        assert env.take_action_cnt >= env.step_lim
    directory = outdir(arm,task)
    video = directory/f'episode{index}_randomized-false_success-{str(bool(success)).lower()}.mp4'
    calls = sum(p['layer_calls'] for p in plans)
    backend = policy._sr_router.backend
    assert all(p['backend'] == backend for p in plans)
    r = dict(task=task,arm=arm,case=policy._sr_case,episode_id=index,canonical_scene_id=index,
             scene_seed=seed,instruction=policy._sr_pair['instruction'],
             initial_observation_sha256=policy._sr_pair['hashes'],pair_path=str(pair),pair_sha256=policy._sr_pair_hash,
             source_manifest_sha256=source_manifest(),schedules_sha256=sha(BANK_FILE),
             backend=backend,numerical_fallback=backend == 'same_mask_eager',
             success=bool(success),failure_reason='' if success else 'native_step_limit',
             steps=int(env.take_action_cnt),step_limit=int(env.step_lim),replans=len(plans),plans=plans,
             total_layer_calls=calls,mean_layer_calls=calls/len(plans),runtime_files=policy._sr_runtime_files,
             total_planning_ms=sum(p['wall_ms'] for p in plans),total_selector_ms=sum(p['selector_ms'] for p in plans),
             total_selection_and_model_ms=sum(p['selection_and_model_ms'] for p in plans),
             warmup_ms=sum(p['warmup_ms'] for p in plans),rollout_wall_s=time.perf_counter()-policy._sr_started,
             video_path=str(video),video_sha256=sha(video),H=32,N=10,replan_steps=8)
    write(directory/'episodes'/f'{index:04d}.json',r)
    print('JOINT_EPISODE_COMPLETE',arm,task,index,seed,success,flush=True)


def install(policy):
    from budget_router import Router
    from runtime_no_coverage import adapt_infer
    from video_policy import PrefillGraph, PromptCache
    from model_io import counters
    import torch._dynamo.config as config
    arm, task = os.environ['SR_ARM'], os.environ['SR_TASK']
    assert policy.action_horizon == 32 and policy.replan_steps == 8 and policy.num_inference_steps == 10
    assert policy.sigma_shift == 5 and policy.seed == 42 and policy.model.torch_dtype == torch.bfloat16
    assert torch.cuda.device_count() == 1 and 'H100' in torch.cuda.get_device_name(0)
    assert torch.backends.cudnn.version() == 90701
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config.cache_size_limit, config.accumulated_cache_size_limit = 256, 1024
    model = policy.model
    native = model.infer_action
    model.mot._ab_selector = model.mot._ab_query_collector = None
    router = Router(model)
    policy._sr_router = router
    infer = adapt_infer(model,router)
    video = PrefillGraph(model.mot.prefill_video_cache_tensor)
    model.mot.prefill_video_cache_tensor = video
    model.encode_prompt = PromptCache(model.encode_prompt)
    runtime_dir = outdir(arm,task)/'runtime'/str(uuid4())
    hardware = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,memory.total,driver_version',
                                        '--format=csv,noheader'],text=True).strip()
    codefiles = sorted(ROUTES.glob('*.py'))
    if arm == 'stage_budget':
        codefiles += sorted((ROOT/'stage').rglob('*.py'))
    runtime = runtime_dir/'RUNTIME.json'
    write(runtime,dict(arm=arm,task=task,schedules_sha256=sha(BANK_FILE),source_manifest_sha256=source_manifest(),
                       masks={b:r['mask_sha256'] for b,r in bank(task,arm).items()},
                       code={str(f):sha(f) for f in codefiles},torch=str(torch.__version__),cuda=torch.version.cuda,
                       cudnn=torch.backends.cudnn.version(),gpu_inventory=hardware,
                       calls_measured='eager same-mask tracer validated against compiled graph',
                       timing='synchronized model and stage observer/controller, warmup excluded'))
    policy._sr_runtime_files = {str(runtime):sha(runtime)}
    if arm == 'stage_budget':
        native_step = policy.step

        @functools.wraps(native_step)
        def step(env, observation):
            if not policy.pending_actions:
                assert observation is not None and policy._sr_snapshot is None
                start = time.perf_counter()
                state = policy._sr_observer.observe(env)
                policy._sr_snapshot = state, (time.perf_counter()-start)*1000
            result = native_step(env,observation)
            assert policy._sr_snapshot is None
            return result
        policy.step = step

    @functools.wraps(native)
    def call(*args, **kwargs):
        params = inspect.signature(native).bind(*args, **kwargs)
        params.apply_defaults()
        p = params.arguments
        assert (p['action_horizon'],p['num_inference_steps'],p['sigma_shift'],p['seed']) == (32,10,5.,42)
        assert not p['compile_action_infer'] and p['action_prior'] is None and p['future_video_noise'] is None
        assert p['start_sigma'] == 1.
        index = policy.planning_calls
        assert index == router.index
        start = time.perf_counter()
        state, observe_ms = None, 0.
        if arm == 'stage_budget':
            state, observe_ms = policy._sr_snapshot
            policy._sr_snapshot = None
            decision = policy._sr_controller.decide(state,index)
        else:
            decision = dict(arm=arm,plan_index=index,budget=fixed_budget(arm,index))
        router.prepare(decision)
        select_ms = (time.perf_counter()-start)*1000 + observe_ms
        prompt = str(p['prompt'])
        warm_ms = 0.
        if index == 0:
            assert policy._sr_prompt is None
            policy._sr_prompt = prompt
            torch.cuda.synchronize()
            begin = time.perf_counter()
            saved, cuda_saved = capture_rng(), torch.cuda.get_rng_state_all()
            router.warming = True
            try:
                infer(*args, **kwargs)
            finally:
                router.warming = False
                restore_rng(saved)
                torch.cuda.set_rng_state_all(cuda_saved)
            assert router.index == index and router.pending is decision
            video.graph.allow_capture = False
            torch.cuda.synchronize()
            warm_ms = (time.perf_counter()-begin)*1000
            gate = runtime_dir/f"gate_{policy._sr_case['scene_id']:04d}.json"
            write(gate,dict(**router.gate,warmup_ms=warm_ms,scene=policy._sr_case['scene_id'],
                            pair_sha256=policy._sr_pair_hash))
            policy._sr_gate = str(gate),sha(gate)
        assert prompt == policy._sr_prompt
        torch.cuda.synchronize()
        before = counters()
        begin = time.perf_counter()
        result = infer(*args, **kwargs)
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter()-begin)*1000
        assert torch.isfinite(result['action']).all() and before == counters()
        def action_bytes(tensor):
            return tensor.detach().float().cpu().contiguous().numpy().tobytes()
        gate, digest = policy._sr_gate
        assert router.last['planning_index'] == index and router.last['decision'] is decision
        row = dict(**router.last,arm=arm,wall_ms=wall_ms,selection_and_model_ms=wall_ms+select_ms,selector_ms=select_ms,
                   stage_observation=state,warmup_gate_path=gate,warmup_gate_sha256=digest,warmup_ms=warm_ms,
                   input_sha256=hashlib.sha256(action_bytes(p['input_image'])+action_bytes(p['proprio'])+prompt.encode()).hexdigest(),
                   action_sha256=hashlib.sha256(action_bytes(result['action'])).hexdigest())
        policy._sr_plans.append(row)
        return result
    model.infer_action = call
