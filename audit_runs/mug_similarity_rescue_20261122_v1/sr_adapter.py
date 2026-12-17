"""Replay canonical scenes; raise budgets only in explicitly recorded plan windows."""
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
from common import (ROOT, PARENT, read, write, sha, case, metadata, pair_path,
                    episode_path, canonical_pair, load_episode, source_control)


def seed_scene(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def capture_rng():
    s = np.random.get_state()
    return dict(python=random.getstate(), numpy=[s[0], s[1].tolist(), s[2], s[3], s[4]], torch=torch.get_rng_state().tolist())


def restore_rng(state):
    def tuples(x): return tuple(tuples(v) for v in x) if isinstance(x, (list, tuple)) else x
    random.setstate(tuples(state['python'])); v = state['numpy']
    np.random.set_state((v[0], np.array(v[1], dtype=np.uint32), v[2], v[3], v[4]))
    torch.set_rng_state(torch.tensor(state['torch'], dtype=torch.uint8))


def load_pair(index): return canonical_pair(os.environ['SR_TASK'], index)


def check_scene(env, instruction, seed, index, info, setup_rng, existing, model):
    from scene_state import restore_native_state
    task = os.environ['SR_TASK']; c = case(task, index)
    model._sr_scene_state = restore_native_state(task, env, info)
    observation = env.get_obs()
    arrays = {key: observation['observation'][key]['rgb'] for key in ('head_camera', 'left_camera', 'right_camera')}
    arrays['proprio'] = observation['joint_action']['vector']
    hashes = {key: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for key, v in arrays.items()}
    actors = [dict(name=a.get_name(), p=a.get_pose().p.tolist(), q=a.get_pose().q.tolist()) for a in env.scene.get_all_actors()]
    assert existing['hashes'] == hashes and existing['actors'] == actors, 'Canonical scene mismatch'
    assert existing['instruction'] == instruction and existing['scene_seed'] == seed
    assert existing['episode_id'] == c['source_canonical_scene_id']
    assert json.loads(json.dumps(setup_rng)) == existing['setup_rng']
    assert json.loads(json.dumps(info)) == existing['episode_info']
    restore_rng(existing['rollout_rng'])
    model._sr_router.reset(c); model._sr_episode = index; model._sr_plans = []
    model._sr_started = time.perf_counter(); model._sr_case = c
    model._sr_control97 = None
    model._sr_historical97 = source_control(c)
    if c['kind'] == 'window': model._sr_control97 = load_episode(task, 'search', c['control_indices'][0])
    trace = Path(os.environ['SR_OUTPUT']) / 'episodes' / f'{index:04d}.plans.jsonl'
    trace.parent.mkdir(parents=True, exist_ok=True); trace.write_text('')
    print('RESCUE_CASE_START', task, index, 'scene', c['scene_id'], c['name'], flush=True)
    write(ROOT / 'jobs/CURRENT_CASE.json', dict(task=task, case=c, phase='rollout'))


def array(x):
    return x.detach().float().cpu().numpy().copy() if torch.is_tensor(x) else np.asarray(x).copy()


def record_episode(env, success, seed, model):
    task, index = os.environ['SR_TASK'], model._sr_episode; c = model._sr_case
    out = Path(os.environ['SR_OUTPUT']); pair = pair_path(task, index)
    video = out / f'episode{index}_randomized-false_success-{str(bool(success)).lower()}.mp4'
    plans = model._sr_plans
    assert len(plans) == model.planning_calls and len(plans) > 0
    budgets = [p['budget'] for p in plans]
    if c['kind'] == 'fixed':
        assert bool(success) == model._sr_historical97['success']
        assert len(plans) == len(model._sr_historical97['plans'])
    record = dict(**metadata('search'), manifest_sha256=sha(ROOT / 'MANIFEST.json'),
        task=task, episode_id=index, canonical_scene_id=c['scene_id'], case=c, scene_seed=seed,
        success=bool(success), scene_state_restoration=model._sr_scene_state,
        runtime_files=model._sr_runtime_files, failure_reason='' if success else 'native_step_limit',
        steps=int(env.take_action_cnt), step_limit=int(env.step_lim), replans=len(plans), plans=plans,
        total_layer_calls=sum(budgets), mean_layer_calls=sum(budgets)/len(budgets), high_plans=budgets.count(165),
        total_planning_ms=sum(p['wall_ms'] for p in plans),
        rollout_wall_s=time.perf_counter()-model._sr_started,
        pair_path=str(pair), pair_sha256=sha(pair), video_path=str(video), video_sha256=sha(video),
        H=32, N=10, replan_steps=8, diagnostic_io_in_rollout_wall=True)
    write(episode_path(task, 'search', index), record)
    from analyze import analyze
    analyze()
    print('RESCUE_CASE_COMPLETE', task, index, c['name'], 'success', success,
          'high_plans', record['high_plans'], 'plans', len(plans), 'calls', record['total_layer_calls'], flush=True)


def install(policy):
    from runtime import adapt_infer
    from budget_router import Router
    from video_policy import PrefillGraph, PromptCache
    from model_io import counters
    assert (policy.action_horizon, policy.num_inference_steps, policy.replan_steps) == (32, 10, 8)
    assert policy.sigma_shift == 5. and policy.seed == 42 and policy.model.torch_dtype == torch.bfloat16
    assert torch.cuda.device_count() == 1 and 'H100' in torch.cuda.get_device_name(0)
    assert torch.backends.cudnn.version() == 90701
    torch.set_num_threads(8); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    import torch._dynamo.config as config
    config.cache_size_limit = 256; config.accumulated_cache_size_limit = 1024
    model = policy.model; native = model.infer_action
    model.mot._ab_selector = None; model.mot._ab_query_collector = None
    router = Router(model); policy._sr_router = router; infer = adapt_infer(model, router)
    video = PrefillGraph(model.mot.prefill_video_cache_tensor); model.mot.prefill_video_cache_tensor = video
    model.encode_prompt = PromptCache(model.encode_prompt)
    out = Path(os.environ['SR_OUTPUT']); runtime = out / 'runtime' / str(uuid.uuid4()); runtime.mkdir(parents=True)
    write(runtime / 'RUNTIME.json', dict(manifest_sha256=sha(ROOT / 'MANIFEST.json'),
        torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        gpu_inventory=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),
        backend='Existing whole-loop ACS graphs97/165, exactly one per plan; no signal readout',
        plan_timing='infer_action through CPU return; excludes warmup and diagnostic serialization',
        study='Retrospective plan-window search on selected historical discrepancies; not a deployable selector'))
    policy._sr_runtime_files = {str(runtime / 'RUNTIME.json'): sha(runtime / 'RUNTIME.json')}
    warmed = {}; policy._sr_plans = []

    @functools.wraps(native)
    def call(*args, **kwargs):
        bound = inspect.signature(native).bind(*args, **kwargs); bound.apply_defaults(); c = bound.arguments
        assert (c['action_horizon'], c['num_inference_steps'], c['sigma_shift']) == (32, 10, 5.)
        assert not c['compile_action_infer'] and c['action_prior'] is None and c['start_sigma'] == 1.
        assert c['seed'] == 42 and c['future_video_noise'] is None
        prompt = c['prompt']; warmup_ms = 0.
        if prompt not in warmed:
            torch.cuda.synchronize(); started = time.perf_counter(); router.warming = True
            saved = capture_rng(); saved_cuda = torch.cuda.get_rng_state_all()
            try: infer(*args, **kwargs)
            finally:
                router.warming = False; restore_rng(saved); torch.cuda.set_rng_state_all(saved_cuda)
            router.freeze(); video.graph.allow_capture = False
            torch.cuda.synchronize(); warmup_ms = (time.perf_counter()-started)*1000
            gate = runtime / f'gate_{hashlib.sha256(str(prompt).encode()).hexdigest()}.json'
            write(gate, dict(**router.gate, warmup_ms=warmup_ms)); warmed[prompt] = (str(gate), sha(gate))
            print('RESCUE_POLICY_WARMED', router.gate, round(warmup_ms), flush=True)
        assert router.plan_index == policy.planning_calls
        before = counters(); torch.cuda.synchronize(); started = time.perf_counter()
        result = infer(*args, **kwargs)
        torch.cuda.synchronize(); elapsed = (time.perf_counter()-started)*1000
        assert torch.isfinite(result['action']).all() and before == counters()
        action = array(result['action']); image = array(c['input_image']); proprio = array(c['proprio'])
        action_hash = hashlib.sha256(action.tobytes()).hexdigest()
        input_hash = hashlib.sha256(image.tobytes()+proprio.tobytes()+str(prompt).encode()).hexdigest()
        i = policy.planning_calls; spec = policy._sr_case; prefix_matches = True
        if spec['kind'] == 'window' and i < spec['start']:
            ctrl = policy._sr_control97['plans']
            assert i < len(ctrl), 'Control97 ended before intervention prefix'
            prefix_matches = ctrl[i]['action_sha256'] == action_hash and ctrl[i]['input_sha256'] == input_hash
            assert prefix_matches, f'Intervention prefix diverged before budget change at plan {i}'
        if spec['kind'] == 'fixed':
            hist = policy._sr_historical97['plans']
            assert i < len(hist) and hist[i]['action_sha256'] == action_hash, f'Historical97 action mismatch at {i}'
        elif i == spec['start']:
            assert policy._sr_control97['plans'][i]['input_sha256'] == input_hash, 'Intervention start input mismatch'
        gate, digest = warmed[prompt]
        row = dict(**router.last, planning_index=i, wall_ms=elapsed, warmup_ms=warmup_ms,
            warmup_gate_path=gate, warmup_gate_sha256=digest, action_sha256=action_hash,
            input_sha256=input_hash, prefix_matches_control97=prefix_matches,
            action=action.tolist(), proprio=proprio.tolist())
        # Preserve causal inputs for later world-feature analysis without extra model evaluations.
        save_input = True
        if save_input:
            p = out / 'inputs' / f'{policy._sr_episode:04d}' / f'{i:04d}.npz'; p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez_compressed(f, input_image=image, proprio=proprio, action=action, prompt=str(prompt), seed=42)
            tmp.replace(p); row.update(inputs_path=str(p), inputs_sha256=sha(p),
                input_dtypes={k:str(c[k].dtype) for k in ('input_image','proprio')})
        policy._sr_plans.append(row)
        with (out / 'episodes' / f'{policy._sr_episode:04d}.plans.jsonl').open('a') as f:
            f.write(json.dumps(row, allow_nan=False)+'\n')
        return result
    model.infer_action = call
