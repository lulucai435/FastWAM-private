"""Paired fixed97, acquire-once and fixed-fourth-plan prospective runtime."""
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
from common import (ROOT, write, sha, case, metadata, pair_path,
                    episode_path, canonical_pair, load_control_episode, first_acquire_index0, scheduled_index0)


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


def load_pair(index):
    return canonical_pair(os.environ['SR_TASK'], index)


def array(value):
    return value.detach().float().cpu().numpy().copy() if torch.is_tensor(value) else np.asarray(value).copy()


def json_snapshot(value):
    """Freeze mutable observer/controller records and reject nonfinite values."""
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def make_controller(arm, schedule):
    from stage_controller import StageController
    from position_controller import PositionController
    if arm == 'yoked_once':
        return PositionController(schedule)
    if arm in ('fixed97', 'acquire_once'):
        return StageController(arm)
    raise ValueError(('Unsupported timing-shift arm', arm))


def verify_control_prefix(control_episode, already_diverged, index, budget,
                          input_hash, action_hash, stage_hash):
    """Check every common-prefix plan, including the upgrade plan's inputs.

    Only the already-executed prefix decides whether validation applies.
    A high-budget action may differ, but its current input and state may not.
    """
    checked = control_episode is not None and not already_diverged
    if checked:
        control = control_episode['plans']
        assert index < len(control), 'Baseline ended before an identical-prefix intervention'
        assert control[index]['budget'] == 97, 'Control prefix is not fixed97'
        assert control[index]['input_sha256'] == input_hash, f'Input prefix changed at plan {index}'
        assert control[index]['stage_observation_sha256'] == stage_hash, \
            f'Privileged state prefix changed at plan {index}'
        if budget == 97:
            assert control[index]['action_sha256'] == action_hash, f'Action prefix changed at plan {index}'
    return dict(prefix_checked=checked,
                prefix_matches_control97=True if checked else None,
                prefix_action_checked=checked and budget == 97)


def check_scene(env, instruction, seed, index, info, setup_rng, existing, model):
    from stage_observer import StageObserver
    task = os.environ['SR_TASK']
    spec = case(task, index)
    assert task in ('handover_block', 'hanging_mug')
    assert spec['scene_id'] == index // 3
    assert spec['arm'] == ('fixed97', 'acquire_once', 'yoked_once')[index % 3]
    # These two tasks require no expert-initialized success-check fields.
    model._sr_scene_state = {}
    observation = env.get_obs()
    arrays = {key: observation['observation'][key]['rgb']
              for key in ('head_camera', 'left_camera', 'right_camera')}
    arrays['proprio'] = observation['joint_action']['vector']
    hashes = {key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
              for key, value in arrays.items()}
    actors = [dict(name=actor.get_name(), p=actor.get_pose().p.tolist(), q=actor.get_pose().q.tolist())
              for actor in env.scene.get_all_actors()]
    if existing is None:
        assert spec['arm'] == 'fixed97', 'Only the baseline admits a new scene'
        path = pair_path(task, index)
        assert not path.exists(), 'Canonical pair cannot be overwritten'
        existing = dict(manifest_sha256=sha(ROOT / 'MANIFEST.json'),
                        task=task, episode_id=spec['scene_id'], scene_seed=seed,
                        instruction=instruction, episode_info=info, setup_rng=setup_rng,
                        rollout_rng=capture_rng(), hashes=hashes, actors=actors,
                        perturbation=json_snapshot(spec['perturbation']),
                        initial_perturbation=json_snapshot(env._sr_initial_perturbation),
                        admission='native_expert_before_any_model_outcome')
        write(path, existing)
        print('TIMING_SHIFT_SCENE_ADMITTED', task, spec['scene_id'], seed, flush=True)
    assert existing['hashes'] == hashes and existing['actors'] == actors, 'Canonical scene mismatch'
    assert existing['instruction'] == instruction and existing['scene_seed'] == seed
    assert existing['task'] == task and existing['episode_id'] == spec['scene_id']
    assert existing['perturbation'] == json_snapshot(spec['perturbation']), 'Scene perturbation spec changed'
    assert existing['initial_perturbation'] == json_snapshot(env._sr_initial_perturbation), \
        'Native initial-position perturbation changed'
    restore_rng(existing['rollout_rng'])
    schedule = scheduled_index0(task, spec)
    model._sr_schedule = schedule
    model._sr_router.reset(dict(spec, scheduled_index0=schedule))
    model._sr_episode = index
    model._sr_case = spec
    model._sr_plans = []
    model._sr_observer = StageObserver(task)
    model._sr_observer.reset()
    model._sr_controller = make_controller(spec['arm'], schedule)
    model._sr_controller.reset()
    model._sr_stage_package = None
    model._sr_diverged = False
    model._sr_control97 = None
    if spec['arm'] != 'fixed97':
        model._sr_control97 = load_control_episode(task, index)
        assert model._sr_control97 is not None, 'Baseline must finish before intervention'
        assert model._sr_control97['canonical_scene_id'] == spec['scene_id']
        assert model._sr_control97['episode_id'] == spec['scene_id'] * 3
        assert model._sr_control97['pair_sha256'] == sha(pair_path(task, index))
    trace = Path(os.environ['SR_OUTPUT']) / 'episodes' / f'{index:04d}.plans.jsonl'
    trace.parent.mkdir(parents=True, exist_ok=True)
    trace.write_text('')
    write(ROOT / 'jobs/CURRENT_CASE.json', dict(task=task, case=spec, scene_seed=seed, phase='rollout'))
    model._sr_started = time.perf_counter()
    print('TIMING_SHIFT_CASE_START', task, index, 'scene', spec['scene_id'], spec['arm'], flush=True)


def install_stage_step(policy):
    """Only read the simulator when a new chunk is needed; never advance it."""
    native_step = policy.step

    @functools.wraps(native_step)
    def step(task_env, observation):
        replanning = not policy.pending_actions
        if replanning:
            assert observation is not None, 'Replanning requires the current observation'
            assert policy._sr_stage_package is None
            assert policy._sr_router.plan_index == policy.planning_calls
            started = time.perf_counter()
            snapshot = policy._sr_observer.observe(task_env)
            observer_ms = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            if policy._sr_case['arm'] == 'yoked_once':
                # This controller accepts only its own sequential plan counter.
                decision = policy._sr_controller.decide(policy.planning_calls)
            else:
                decision = policy._sr_controller.decide(snapshot, policy.planning_calls)
            controller_ms = (time.perf_counter() - started) * 1000
            selector_ms = observer_ms + controller_ms
            snapshot, decision = json_snapshot(snapshot), json_snapshot(decision)
            policy._sr_stage_package = dict(stage_observation=snapshot, decision=decision,
                                            observer_ms=observer_ms, controller_ms=controller_ms,
                                            selector_ms=selector_ms,
                                            stage_observation_sha256=json_sha(snapshot))
            policy._sr_router.prepare_decision(policy.planning_calls, decision)
        result = native_step(task_env, observation)
        if replanning:
            assert policy._sr_router.pending_decision is None, 'Inference did not consume the decision'
            assert policy._sr_stage_package is None, 'Inference did not consume stage diagnostics'
            assert policy._sr_router.plan_index == policy.planning_calls
        return result

    policy.step = step


def record_episode(env, success, seed, model):
    task, index = os.environ['SR_TASK'], model._sr_episode
    spec = model._sr_case
    out = Path(os.environ['SR_OUTPUT'])
    pair = pair_path(task, index)
    video = out / f'episode{index}_randomized-false_success-{str(bool(success)).lower()}.mp4'
    plans = model._sr_plans
    assert len(plans) == model.planning_calls and plans
    budgets = [p['budget'] for p in plans]
    assert budgets[0] == 97 and budgets.count(165) <= 1
    assert model._sr_router.pending_decision is None and model._sr_stage_package is None
    if spec['arm'] == 'fixed97':
        assert budgets.count(165) == 0
    elif spec['arm'] == 'yoked_once':
        assert budgets == [165 if i == model._sr_schedule else 97 for i in range(len(plans))]
    elif spec['arm'] == 'acquire_once':
        observed = next((i for i, b in enumerate(budgets) if b == 165), None)
        assert observed == first_acquire_index0(model._sr_control97), 'Observed state trigger disagrees with fixed97 prefix'
    if model._sr_control97 is not None and not model._sr_diverged:
        control = model._sr_control97
        assert (bool(success), int(env.take_action_cnt), len(plans)) == (
            control['success'], control['steps'], control['replans']), 'Untriggered branch changed rollout'
    record = dict(**metadata('search'), manifest_sha256=sha(ROOT / 'MANIFEST.json'),
        task=task, episode_id=index, canonical_scene_id=spec['scene_id'], case=spec, scene_seed=seed,
        success=bool(success), scene_state_restoration=model._sr_scene_state,
        scheduled_index0=model._sr_schedule, donor_scene_id=spec.get('donor_scene_id'),
        runtime_files=model._sr_runtime_files, failure_reason='' if success else 'native_step_limit',
        steps=int(env.take_action_cnt), step_limit=int(env.step_lim), replans=len(plans), plans=plans,
        total_layer_calls=sum(budgets), mean_layer_calls=sum(budgets) / len(budgets),
        high_plans=budgets.count(165), trigger_plan=next((i for i, b in enumerate(budgets) if b == 165), None),
        triggered=165 in budgets, total_planning_ms=sum(p['wall_ms'] for p in plans),
        total_selector_ms=sum(p['selector_ms'] for p in plans),
        total_observer_ms=sum(p['observer_ms'] for p in plans),
        total_controller_ms=sum(p['controller_ms'] for p in plans),
        total_selection_and_model_ms=sum(p['selection_and_model_ms'] for p in plans),
        diagnostic_io_ms=sum(p['diagnostic_io_ms'] for p in plans),
        warmup_ms=sum(p['warmup_ms'] for p in plans),
        rollout_wall_s=time.perf_counter() - model._sr_started,
        pair_path=str(pair), pair_sha256=sha(pair), video_path=str(video), video_sha256=sha(video),
        H=32, N=10, replan_steps=8, diagnostic_io_in_rollout_wall=True,
        rollout_wall_includes_first_use_warmup=True)
    write(episode_path(task, 'search', index), record)
    from analyze import analyze
    analyze()
    print('TIMING_SHIFT_CASE_COMPLETE', task, index, spec['arm'], 'success', success,
          'trigger', record['trigger_plan'], 'plans', len(plans), 'calls', record['total_layer_calls'], flush=True)


def install(policy):
    from runtime import adapt_infer
    from budget_router import Router
    from video_policy import PrefillGraph, PromptCache
    from model_io import counters
    assert (policy.action_horizon, policy.num_inference_steps, policy.replan_steps) == (32, 10, 8)
    assert policy.sigma_shift == 5. and policy.seed == 42 and policy.model.torch_dtype == torch.bfloat16
    assert torch.cuda.device_count() == 1 and 'H100' in torch.cuda.get_device_name(0)
    assert torch.backends.cudnn.version() == 90701
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import torch._dynamo.config as config
    config.cache_size_limit = 256
    config.accumulated_cache_size_limit = 1024
    model, native = policy.model, policy.model.infer_action
    model.mot._ab_selector = None
    model.mot._ab_query_collector = None
    router = Router(model)
    policy._sr_router = router
    infer = adapt_infer(model, router)
    video = PrefillGraph(model.mot.prefill_video_cache_tensor)
    model.mot.prefill_video_cache_tensor = video
    model.encode_prompt = PromptCache(model.encode_prompt)
    out = Path(os.environ['SR_OUTPUT'])
    runtime = out / 'runtime' / str(uuid.uuid4())
    runtime.mkdir(parents=True)
    write(runtime / 'RUNTIME.json', dict(manifest_sha256=sha(ROOT / 'MANIFEST.json'),
        torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        gpu_inventory=subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.total', '--format=csv,noheader'],
            text=True).strip(),
        backend='Existing whole-loop compiled ACS graphs97/165; exactly one per scored plan',
        selector='acquire_once: frozen current/past privileged-state rules; yoked_once: plan index only; fixed97:97',
        plan_timing='wall_ms: infer_action through synchronized return; observer_ms and controller_ms measured separately; '
                    'selector_ms: observer+controller for all arms; '
                    'selection_and_model_ms: their sum, excluding image/proprio preprocessing, warmup and diagnostics',
        rollout_timing='Includes simulator, observation rendering, warmup and diagnostic serialization',
        study='Prospective new-scene timing-shift comparison with fixed97, acquire_once and yoked_once'))
    policy._sr_runtime_files = {str(runtime / 'RUNTIME.json'): sha(runtime / 'RUNTIME.json')}
    warmed = {}
    policy._sr_plans = []

    @functools.wraps(native)
    def call(*args, **kwargs):
        bound = inspect.signature(native).bind(*args, **kwargs)
        bound.apply_defaults()
        params = bound.arguments
        assert (params['action_horizon'], params['num_inference_steps'], params['sigma_shift']) == (32, 10, 5.)
        assert not params['compile_action_infer'] and params['action_prior'] is None and params['start_sigma'] == 1.
        assert params['seed'] == 42 and params['future_video_noise'] is None
        assert policy._sr_stage_package is not None and router.pending_decision is not None
        package = policy._sr_stage_package
        pending_before = json_snapshot(router.pending_decision)
        prompt, warmup_ms = params['prompt'], 0.
        if prompt not in warmed:
            torch.cuda.synchronize()
            started = time.perf_counter()
            router.warming = True
            saved, saved_cuda = capture_rng(), torch.cuda.get_rng_state_all()
            try:
                infer(*args, **kwargs)
            finally:
                router.warming = False
                restore_rng(saved)
                torch.cuda.set_rng_state_all(saved_cuda)
            assert router.pending_decision == pending_before and router.plan_index == policy.planning_calls
            router.freeze()
            video.graph.allow_capture = False
            torch.cuda.synchronize()
            warmup_ms = (time.perf_counter() - started) * 1000
            gate = runtime / f'gate_{hashlib.sha256(str(prompt).encode()).hexdigest()}.json'
            write(gate, dict(**router.gate, warmup_ms=warmup_ms))
            warmed[prompt] = (str(gate), sha(gate))
            print('TIMING_SHIFT_POLICY_WARMED', router.gate, round(warmup_ms), flush=True)
        assert router.plan_index == policy.planning_calls
        before = counters()
        torch.cuda.synchronize()
        started = time.perf_counter()
        result = infer(*args, **kwargs)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000
        assert torch.isfinite(result['action']).all() and before == counters()
        diagnostic_started = time.perf_counter()
        action = array(result['action'])
        image, proprio = array(params['input_image']), array(params['proprio'])
        action_hash = hashlib.sha256(action.tobytes()).hexdigest()
        input_hash = hashlib.sha256(image.tobytes() + proprio.tobytes() + str(prompt).encode()).hexdigest()
        index = policy.planning_calls
        assert router.last['plan_index'] == index and router.last['decision'] == package['decision']
        prefix = verify_control_prefix(
            policy._sr_control97, policy._sr_diverged, index, router.last['budget'],
            input_hash, action_hash, package['stage_observation_sha256'])
        gate, digest = warmed[prompt]
        row = dict(**router.last, planning_index=index, wall_ms=elapsed, inference_ms=elapsed,
                   selector_ms=package['selector_ms'], selection_and_model_ms=elapsed + package['selector_ms'],
                   observer_ms=package['observer_ms'], controller_ms=package['controller_ms'],
                   diagnostic_state_used_for_decision=policy._sr_case['arm'] == 'acquire_once',
                   stage_observation=package['stage_observation'],
                   stage_observation_sha256=package['stage_observation_sha256'],
                   **prefix,
                   warmup_ms=warmup_ms, warmup_gate_path=gate, warmup_gate_sha256=digest,
                   action_sha256=action_hash, input_sha256=input_hash,
                   action=action.tolist(), proprio=proprio.tolist())
        row.update(input_dtypes={key: str(params[key].dtype) for key in ('input_image', 'proprio')},
                   diagnostic_io_ms=(time.perf_counter() - diagnostic_started) * 1000)
        policy._sr_plans.append(row)
        with (out / 'episodes' / f'{policy._sr_episode:04d}.plans.jsonl').open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        policy._sr_diverged = policy._sr_diverged or row['budget'] == 165
        policy._sr_stage_package = None
        return result

    model.infer_action = call
    install_stage_step(policy)
