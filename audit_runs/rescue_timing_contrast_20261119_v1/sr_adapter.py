"""Frozen failed-scene window-budget runtime with read-only physics diagnostics."""
import functools
import hashlib
import inspect
import math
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
                    episode_path, canonical_pair, load_control_episode, budget_for)

# Audited native success predicates need no expert-only state restoration.
AUDITED_TASKS = ('handover_block', 'hanging_mug')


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
    """Freeze mutable diagnostics and reject nonfinite values."""
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def make_controller(spec):
    from budget_controller import WindowBudgetController
    return WindowBudgetController(spec)


def verify_control_prefix(control_episode, already_intervened, index, budget,
                          input_hash, action_hash, stage_hash):
    """Match the old97 prefix through the first165 plan's current inputs.

    High-budget actions may change. Once one has executed, subsequent inputs,
    states, and actions are diagnostics rather than equality requirements.
    """
    assert control_episode is not None, 'A frozen fixed97 control is required'
    checked = not already_intervened
    if checked:
        control = control_episode['plans']
        assert index < len(control), 'Baseline ended before an identical-prefix intervention'
        assert control[index]['budget'] == 97, 'Control prefix is not fixed97'
        assert control[index]['input_sha256'] == input_hash, f'Input prefix changed at plan {index}'
        assert control[index]['stage_observation_sha256'] == stage_hash, \
            f'Physical state prefix changed at plan {index}'
        if budget == 97:
            assert control[index]['action_sha256'] == action_hash, f'Action prefix changed at plan {index}'
    return dict(prefix_checked=checked,
                prefix_matches_control97=True if checked else None,
                prefix_action_checked=checked and budget == 97)


def control_divergence(control_episode, index, input_hash, action_hash, stage_hash):
    """Return an observed difference from old97, independently of enforcement."""
    control = control_episode['plans']
    if index >= len(control):
        return dict(plan_index0=index, fields=['control_episode_ended'], control_available=False)
    fields = [key for key, value in (('input_sha256', input_hash),
                                    ('stage_observation_sha256', stage_hash),
                                    ('action_sha256', action_hash)) if control[index][key] != value]
    return dict(plan_index0=index, fields=fields, control_available=True) if fields else None


def check_scene(env, instruction, seed, index, info, setup_rng, existing, model):
    from stage_observer import StageObserver
    task = os.environ['SR_TASK']
    spec = case(task, index)
    assert task in AUDITED_TASKS
    assert spec['case_id'] == index and spec['kind'] == 'window' and spec['arm'] == 'window165'
    assert existing is not None, 'Frozen canonical scene required; no new admission'
    model._sr_scene_state = {}
    observation = env.get_obs()
    arrays = {key: observation['observation'][key]['rgb']
              for key in ('head_camera', 'left_camera', 'right_camera')}
    arrays['proprio'] = observation['joint_action']['vector']
    hashes = {key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
              for key, value in arrays.items()}
    actors = [dict(name=actor.get_name(), p=actor.get_pose().p.tolist(), q=actor.get_pose().q.tolist())
              for actor in env.scene.get_all_actors()]
    assert existing['hashes'] == hashes and existing['actors'] == actors, 'Canonical scene mismatch'
    assert existing['instruction'] == instruction and existing['scene_seed'] == seed
    assert existing['task'] == task and existing['episode_id'] == spec['source_canonical_scene_id']
    assert json_snapshot(setup_rng) == existing['setup_rng']
    assert json_snapshot(info) == existing['episode_info']
    if 'perturbation' in existing:
        assert existing['perturbation'] == spec['perturbation']
        assert existing['initial_perturbation'] == json_snapshot(env._sr_initial_perturbation)
    else:
        assert not spec.get('perturbation')
    restore_rng(existing['rollout_rng'])
    assert json_snapshot(capture_rng()) == existing['rollout_rng']
    model._sr_router.reset(spec)
    model._sr_episode = index
    model._sr_case = spec
    model._sr_plans = []
    model._sr_started = time.perf_counter()
    model._sr_observer = StageObserver(task)
    model._sr_observer.reset()
    model._sr_controller = make_controller(spec)
    model._sr_controller.reset()
    model._sr_stage_package = None
    model._sr_intervened = False
    model._sr_first_divergence = None
    model._sr_control97 = load_control_episode(task, index)
    assert model._sr_control97 is not None, 'Frozen fixed97 control must exist'
    assert model._sr_control97['canonical_scene_id'] == spec['source_canonical_scene_id']
    assert model._sr_control97['scene_seed'] == seed
    assert model._sr_control97['case']['arm'] == 'fixed97'
    assert model._sr_control97['episode_id'] == spec['control_index']
    assert model._sr_control97['pair_sha256'] == sha(pair_path(task, index))
    trace = Path(os.environ['SR_OUTPUT']) / 'episodes' / f'{index:04d}.plans.jsonl'
    trace.parent.mkdir(parents=True, exist_ok=True)
    trace.write_text('')
    write(ROOT / 'jobs/CURRENT_CASE.json', dict(task=task, case=spec, scene_seed=seed, phase='rollout'))
    print('TIMING_CONTRAST_CASE_START', task, index, 'source_scene', spec['source_canonical_scene_id'], flush=True)


def install_stage_step(policy):
    """Observe only at replans; budget selection receives no physical state."""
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
            # New diagnostic field only. Keep the old stage snapshot/hash intact.
            actual_arm_qpos = {side: [float(v) for v in getattr(task_env.robot,
                'get_' + side + '_arm_real_jointState')()[:-1]] for side in ('left', 'right')}
            if not all(math.isfinite(v) for values in actual_arm_qpos.values() for v in values):
                raise ValueError('Nonfinite actual arm qpos')
            observer_ms = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            decision = policy._sr_controller.decide(policy.planning_calls)
            controller_ms = (time.perf_counter() - started) * 1000
            snapshot, decision = json_snapshot(snapshot), json_snapshot(decision)
            policy._sr_stage_package = dict(stage_observation=snapshot, decision=decision,
                                            actual_arm_qpos=actual_arm_qpos,
                                            observer_ms=observer_ms, controller_ms=controller_ms,
                                            selector_ms=controller_ms,
                                            stage_observation_sha256=json_sha(snapshot))
            policy._sr_router.prepare_decision(policy.planning_calls, decision)
        result = native_step(task_env, observation)
        if replanning:
            assert policy._sr_router.pending_decision is None, 'Inference did not consume the decision'
            assert policy._sr_stage_package is None, 'Inference did not consume diagnostics'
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
    assert budgets == [budget_for(spec, i) for i in range(len(plans))]
    assert model._sr_router.pending_decision is None and model._sr_stage_package is None
    assert all(p['diagnostic_state_used_for_decision'] is False for p in plans)
    high_indices = [i for i, b in enumerate(budgets) if b == 165]
    assert high_indices == list(range(spec['start'], min(spec['start'] + spec['width'], len(plans))))
    for i, plan in enumerate(plans):
        checked = i <= spec['start']
        assert plan['prefix_checked'] == checked
        assert plan['prefix_matches_control97'] is (True if checked else None)
        assert plan['prefix_action_checked'] == (checked and plan['budget'] == 97)
    first_divergence = next((difference for i, plan in enumerate(plans)
                            if (difference := control_divergence(model._sr_control97, i,
                                plan['input_sha256'], plan['action_sha256'],
                                plan['stage_observation_sha256'])) is not None), None)
    assert model._sr_first_divergence == first_divergence
    if not high_indices:
        control = model._sr_control97
        assert len(plans) == control['replans'], 'Unintervened trajectory ended at a different plan'
        assert int(env.take_action_cnt) == control['steps'], 'Unintervened trajectory ended at a different step'
        assert bool(success) == control['success'], 'Unintervened trajectory changed its outcome'
        assert first_divergence is None, 'Unintervened trajectory diverged from fixed97'
    record = dict(**metadata('search'), manifest_sha256=sha(ROOT / 'MANIFEST.json'),
        task=task, episode_id=index, canonical_scene_id=spec['scene_id'],
        source_canonical_scene_id=spec['source_canonical_scene_id'], case=spec, scene_seed=seed,
        success=bool(success), scene_state_restoration=model._sr_scene_state,
        runtime_files=model._sr_runtime_files, failure_reason='' if success else 'native_step_limit',
        steps=int(env.take_action_cnt), step_limit=int(env.step_lim), replans=len(plans), plans=plans,
        total_layer_calls=sum(budgets), mean_layer_calls=sum(budgets) / len(budgets),
        high_plans=budgets.count(165),
        requested_window=dict(start=spec['start'], width=spec['width'],
                              end_exclusive=spec['start'] + spec['width']),
        executed_high_plan_indices0=high_indices,
        incremental_calls_over97_same_length=sum(budgets) - 97 * len(plans),
        first_divergence=first_divergence,
        total_planning_ms=sum(p['wall_ms'] for p in plans),
        total_selector_ms=sum(p['selector_ms'] for p in plans),
        total_observer_ms=sum(p['observer_ms'] for p in plans),
        total_controller_ms=sum(p['controller_ms'] for p in plans),
        total_selection_and_model_ms=sum(p['selection_and_model_ms'] for p in plans),
        diagnostic_io_ms=sum(p['diagnostic_io_ms'] for p in plans),
        warmup_ms=sum(p['warmup_ms'] for p in plans),
        rollout_wall_s=time.perf_counter() - model._sr_started,
        pair_path=str(pair), pair_sha256=sha(pair), video_path=str(video), video_sha256=sha(video),
        H=32, N=10, replan_steps=8, diagnostic_io_in_rollout_wall=True,
        rollout_wall_includes_first_use_warmup=True,
        observer_is_diagnostic_only=True)
    write(episode_path(task, 'search', index), record)
    from analyze import analyze
    analyze()
    print('WINDOW_RESCUE_CASE_COMPLETE', task, index, spec['arm'], 'success', success,
          'plans', len(plans), 'calls', record['total_layer_calls'], flush=True)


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
        selector='Frozen window and zero-based plan index only: 165 inside [start,start+width), otherwise97',
        plan_timing='wall_ms: infer_action through synchronized return; observer_ms and controller_ms measured separately; '
                    'selector_ms: predeclared window controller only; observer is separately timed diagnostic work; '
                    'selection_and_model_ms: model+controller, excluding observer, image/proprio preprocessing, warmup and diagnostics',
        rollout_timing='Includes simulator, observation rendering, warmup and diagnostic serialization',
        study='Retrospective within-scene timing contrasts on five frozen scenes; fixed windows, not an online signal strategy'))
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
            print('WINDOW_RESCUE_POLICY_WARMED', router.gate, round(warmup_ms), flush=True)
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
            policy._sr_control97, policy._sr_intervened, index, router.last['budget'],
            input_hash, action_hash, package['stage_observation_sha256'])
        divergence = control_divergence(policy._sr_control97, index, input_hash, action_hash,
                                        package['stage_observation_sha256'])
        if policy._sr_first_divergence is None and divergence is not None:
            policy._sr_first_divergence = divergence
        gate, digest = warmed[prompt]
        row = dict(**router.last, planning_index=index, wall_ms=elapsed, inference_ms=elapsed,
                   selector_ms=package['selector_ms'], selection_and_model_ms=elapsed + package['selector_ms'],
                   observer_ms=package['observer_ms'], controller_ms=package['controller_ms'],
                   diagnostic_state_used_for_decision=False,
                   actual_arm_qpos=package['actual_arm_qpos'],
                   actual_arm_qpos_units='radian; excludes gripper; diagnostic only',
                   stage_observation=package['stage_observation'],
                   stage_observation_sha256=package['stage_observation_sha256'],
                   **prefix,
                   warmup_ms=warmup_ms, warmup_gate_path=gate, warmup_gate_sha256=digest,
                   action_sha256=action_hash, input_sha256=input_hash,
                   action=action.tolist(), proprio=proprio.tolist())
        path = out / 'inputs' / f'{policy._sr_episode:04d}' / f'{index:04d}.npz'
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        with tmp.open('wb') as stream:
            np.savez_compressed(stream, input_image=image, proprio=proprio, action=action, prompt=str(prompt), seed=42)
        tmp.replace(path)
        row.update(inputs_path=str(path), inputs_sha256=sha(path),
                   input_dtypes={key: str(params[key].dtype) for key in ('input_image', 'proprio')},
                   diagnostic_io_ms=(time.perf_counter() - diagnostic_started) * 1000)
        policy._sr_plans.append(row)
        with (out / 'episodes' / f'{policy._sr_episode:04d}.plans.jsonl').open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        policy._sr_intervened = policy._sr_intervened or row['budget'] == 165
        policy._sr_stage_package = None
        return result

    model.infer_action = call
    install_stage_step(policy)
