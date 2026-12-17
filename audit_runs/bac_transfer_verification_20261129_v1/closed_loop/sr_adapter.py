"""Verify canonical states and record native closed-loop FastWAM/BAC inference."""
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
from common import ROOT, cases, write, sha, pair_path, episode_path, job_dir, protocol, workload


def seed_scene(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def capture_rng():
    value = np.random.get_state()
    return dict(python=random.getstate(),
                numpy=[value[0], value[1].tolist(), value[2], value[3], value[4]],
                torch=torch.get_rng_state().tolist())


def restore_rng(state):
    def tuples(value):
        return tuple(tuples(x) for x in value) if isinstance(value, (list, tuple)) else value
    random.setstate(tuples(state['python']))
    value = state['numpy']
    np.random.set_state((value[0], np.array(value[1], dtype=np.uint32), value[2], value[3], value[4]))
    torch.set_rng_state(torch.tensor(state['torch'], dtype=torch.uint8))


def array(value):
    return value.detach().float().cpu().numpy().copy() if torch.is_tensor(value) else np.asarray(value).copy()


def json_snapshot(value):
    """Freeze mutable observer/controller records and reject nonfinite values."""
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def check_scene(env, instruction, seed, index, info, existing, model):
    from cohort import restore_native_state
    task = os.environ['SR_TASK']
    spec = cases(task)[index]
    assert task in protocol()['tasks']
    assert spec['arm'] == os.environ['SR_ARM']
    arms = protocol()['arms']
    assert spec['scene_id'] == index // len(arms)
    assert spec['arm'] == arms[index % len(arms)]
    model._sr_scene_state = restore_native_state(task, env, info)
    observation = env.get_obs()
    arrays = {key: observation['observation'][key]['rgb']
              for key in ('head_camera', 'left_camera', 'right_camera')}
    arrays['proprio'] = observation['joint_action']['vector']
    hashes = {key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
              for key, value in arrays.items()}
    actors = [dict(name=actor.get_name(), p=actor.get_pose().p.tolist(), q=actor.get_pose().q.tolist())
              for actor in env.scene.get_all_actors()]
    articulations = []
    for art in env.scene.get_all_articulations():
        pose = art.get_root_pose()
        articulations.append(dict(name=art.get_name(), p=pose.p.tolist(), q=pose.q.tolist(),
                                  qpos=art.get_qpos().tolist(), qvel=art.get_qvel().tolist()))
    # Compare portable numerical states, independent of engine-assigned object order.
    initial = dict(actors=sorted(actors,key=json_sha), articulations=sorted(articulations,key=json_sha),
                   native_success_setup=model._sr_scene_state)
    assert existing['hashes'] == hashes, 'Canonical initial RGB or proprio differs'
    assert existing['initial_state'] == initial, 'Canonical asset poses or robot state differ'
    assert existing['instruction'] == instruction and existing['scene_seed'] == seed
    assert (existing['task'], existing['episode_id']) == (task, spec['scene_id'])
    restore_rng(existing['rollout_rng'])
    if model._sr_router is not None:
        model._sr_router.reset(spec)
    model._sr_case = spec
    model._sr_plans = []
    model._sr_pair = existing
    model._sr_pair_sha = sha(pair_path(task, spec['scene_id']))
    model._sr_started = time.perf_counter()
    trace = Path(os.environ['SR_OUTPUT'])/'episodes'/f'{index:04d}.plans.jsonl'
    trace.parent.mkdir(parents=True, exist_ok=True)
    trace.write_text('')
    write(job_dir(task,spec['arm'])/'CURRENT_CASE.json', dict(task=task, case=spec, scene_seed=seed, phase='rollout'))


def record_episode(env, success, seed, policy):
    case = policy._sr_case
    task, arm = case['task'], case['arm']
    pair = pair_path(task, case['scene_id'])
    assert policy._sr_pair_sha == sha(pair)
    plans = policy._sr_plans
    assert len(plans) == policy.planning_calls > 0
    w = workload(task, arm)
    assert all(plan['arm'] == arm and all(plan[k] == v for k,v in w.items()) for plan in plans)
    video = Path(os.environ['SR_OUTPUT'])/f"episode{case['case_id']}_randomized-false_success-{str(bool(success)).lower()}.mp4"
    record = dict(task=task, episode_id=case['case_id'], canonical_scene_id=case['scene_id'], case=case,
                  scene_seed=seed, instruction=policy._sr_pair['instruction'],
                  initial_observation_sha256=policy._sr_pair['hashes'], pair_path=str(pair), pair_sha256=sha(pair),
                  source_manifest_sha256=protocol()['source_manifest_sha256'], manifest_sha256=sha(ROOT/'MANIFEST.json'),
                  success=bool(success), steps=int(env.take_action_cnt), step_limit=int(env.step_lim),
                  failure_reason='' if success else 'native_step_limit', replans=len(plans), plans=plans,
                  total_refreshed_submodules=sum(p['refreshed_submodules'] for p in plans),
                  total_refreshed_by_kind={k:sum(p['refreshed_by_kind'][k] for p in plans) for k in w['refreshed_by_kind']},
                  total_planning_ms=sum(p['wall_ms'] for p in plans),
                  total_selection_and_model_ms=sum(p['selection_and_model_ms'] for p in plans),
                  warmup_ms=sum(p['warmup_ms'] for p in plans),
                  rollout_wall_s=time.perf_counter()-policy._sr_started,
                  video_path=str(video),video_sha256=sha(video),runtime_files=policy._sr_runtime_files,
                  H=32,N=10,replan_steps=8)
    write(episode_path(task, case['case_id']), record)
    from analyze import report
    report()
    print('BASELINE_EPISODE',task,case['scene_id'],arm,success,len(plans),flush=True)


def install(policy):
    from budget_router import Router, full300_gate
    from model_io import counters
    arm, task = os.environ['SR_ARM'], os.environ['SR_TASK']
    assert (policy.action_horizon, policy.num_inference_steps, policy.replan_steps) == (32, 10, 8)
    assert policy.sigma_shift == 5. and policy.seed == 42 and policy.model.torch_dtype == torch.bfloat16
    assert torch.cuda.device_count() == 1
    model, native = policy.model, policy.model.infer_action
    router, video, infer = None, None, native
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if arm in protocol()['arms']:
        from runtime import adapt_infer
        from video_policy import PrefillGraph, PromptCache
        import torch._dynamo.config as config
        config.cache_size_limit = 256
        config.accumulated_cache_size_limit = 1024
        model.mot._ab_selector = None
        model.mot._ab_query_collector = None
        router = Router(model)
        infer = adapt_infer(model, router)
        video = PrefillGraph(model.mot.prefill_video_cache_tensor)
        model.mot.prefill_video_cache_tensor = video
        model.encode_prompt = PromptCache(model.encode_prompt)
    elif arm != 'full300':
        raise ValueError(arm)
    policy._sr_router = router
    out = Path(os.environ['SR_OUTPUT'])
    runtime_dir = out/'runtime'/str(uuid.uuid4())
    runtime_dir.mkdir(parents=True)
    runtime_file = runtime_dir/'RUNTIME.json'
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
    write(runtime_file,dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),torch=torch.__version__,
                            cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                            arm=arm, gpu_inventory=gpu, native_eager=arm=='full300',
                            backend='released native infer_action' if arm=='full300' else 'same compiled BACLoop; post-BUA timing intervention',
                            scope='synchronized model call; BAC dispatch included; warmup and reporting excluded'))
    policy._sr_runtime_files = {str(runtime_file):sha(runtime_file)}
    warmed = {}
    w = workload(task, arm)

    @functools.wraps(native)
    def call(*args, **kwargs):
        bound = inspect.signature(native).bind(*args, **kwargs)
        bound.apply_defaults()
        params = bound.arguments
        assert (params['action_horizon'],params['num_inference_steps'],params['sigma_shift']) == (32,10,5.)
        assert params['seed']==42 and params['action_prior'] is None and params['start_sigma']==1.
        assert not params['compile_action_infer'] and params['future_video_noise'] is None
        index = policy.planning_calls
        decision = dict(arm=arm,plan_index=index)
        started = time.perf_counter()
        if router is not None:
            router.prepare_decision(index,decision)
        dispatch_ms = (time.perf_counter()-started)*1000 if router is not None else 0.
        prompt = str(params['prompt'])
        warmup_ms = 0.
        if prompt not in warmed:
            torch.cuda.synchronize()
            started = time.perf_counter()
            saved, cuda_states = capture_rng(), torch.cuda.get_rng_state_all()
            try:
                if router is None:
                    gate = full300_gate(model,native,args,kwargs)
                else:
                    pending = json_snapshot(router.pending_decision)
                    router.warming = True
                    try:
                        infer(*args, **kwargs)
                    finally:
                        router.warming = False
                    assert router.pending_decision == pending and router.plan_index == index
                    router.freeze()
                    video.graph.allow_capture = False
                    gate = router.gate
            finally:
                restore_rng(saved)
                torch.cuda.set_rng_state_all(cuda_states)
            torch.cuda.synchronize()
            warmup_ms = (time.perf_counter()-started)*1000
            assert gate['passed']
            gf = runtime_dir/f'gate_{hashlib.sha256(prompt.encode()).hexdigest()}.json'
            write(gf,dict(**gate,warmup_ms=warmup_ms))
            warmed[prompt] = gf,sha(gf)
        before = counters() if router is not None else None
        torch.cuda.synchronize()
        started = time.perf_counter()
        result = infer(*args, **kwargs)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter()-started)*1000
        assert torch.isfinite(result['action']).all()
        if router is None:
            counted = dict(**w,arm=arm,plan_index=index,decision=decision,shadow_extra_submodule_calls=0)
        else:
            assert before == counters() and router.last['decision'] == decision
            counted = router.last
        assert all(counted[k] == v for k,v in w.items())
        gate_path,gate_hash = warmed[prompt]
        action = array(result['action'])
        assert action.shape[-2]==policy.action_horizon
        image,proprio = array(params['input_image']), array(params['proprio'])
        row = dict(**counted, wall_ms=elapsed, selection_and_model_ms=elapsed+dispatch_ms,
                   dispatch_ms=dispatch_ms,warmup_ms=warmup_ms,warmup_gate_path=str(gate_path),
                   warmup_gate_sha256=gate_hash, action_sha256=hashlib.sha256(action.tobytes()).hexdigest(),
                   executed_prefix_action_sha256=hashlib.sha256(action[...,:policy.replan_steps,:].tobytes()).hexdigest(),
                   input_sha256=hashlib.sha256(image.tobytes()+proprio.tobytes()+prompt.encode()).hexdigest())
        policy._sr_plans.append(row)
        with (out/'episodes'/f"{policy._sr_case['case_id']:04d}.plans.jsonl").open('a') as trace:
            trace.write(json.dumps(row,allow_nan=False)+'\n')
        return result
    model.infer_action = call
