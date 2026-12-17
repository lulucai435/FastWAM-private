"""Frozen terminal97_no_coverage mask in the original paired Compile+CUDA Graph evaluator."""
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

from run_common import (ROOT, PARENT, SCHEDULE_SOURCE, BASE, read, write, sha, episode_path,
                        load_episode, pair_path, canonical_pair, fixed_schedule,
                        schedule_metadata)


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
    assert existing is not None, 'Static terminal97_no_coverage requires canonical scenes'
    assert existing['hashes'] == hashes, 'Initial observation mismatch'
    assert existing['actors'] == actors, 'Initial actor pose mismatch'
    assert existing['instruction'] == instruction and existing['scene_seed'] == seed
    assert existing['episode_id'] == index
    assert json.loads(json.dumps(setup_rng)) == existing['setup_rng']
    assert json.loads(json.dumps(info)) == existing['episode_info']
    restore_rng(existing['rollout_rng'])
    model._sr_episode = index
    model._sr_plans = []
    model._sr_started = time.perf_counter()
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
    write(episode_path(task, method, index), dict(
        manifest_sha256=sha(ROOT / 'MANIFEST.json'), parent_manifest_sha256=sha(PARENT / 'MANIFEST.json'),
        **schedule_metadata(method), task=task, episode_id=index, scene_seed=seed, success=bool(success),
        scene_state_restoration=model._sr_scene_state, runtime_files=model._sr_runtime_files,
        failure_reason='' if success else 'native_step_limit', steps=int(env.take_action_cnt),
        step_limit=int(env.step_lim), replans=int(model.planning_calls), plans=plans,
        rollout_wall_s=time.perf_counter()-model._sr_started,
        pair_path=str(pair), pair_sha256=sha(pair), video_path=str(video), video_sha256=sha(video),
        H=32, N=10, replan_steps=8, condition='demo_clean', instruction_type='unseen'))
    from analyze import analyze
    analyze()
    print('EPISODE_COMPLETE', task, index, bool(success), len(plans), flush=True)


class CallCounter:
    def __init__(self, mask):
        self.mask = mask
        self.reset()

    def reset(self):
        """Start the observation pass for a newly encountered prompt."""
        self.visits = 0
        self.calls = 0

    def __call__(self, step, layer, before, after, residual, skip):
        assert (step, layer) == divmod(self.visits, 30)
        assert bool(skip) == self.mask[step][layer]
        self.visits += 1
        self.calls += int(not skip)

    def finish(self):
        assert self.visits == 300
        assert self.calls == 300 - sum(map(sum, self.mask))
        return self.calls


def consistency_metrics(compiled, eager):
    assert compiled.shape == eager.shape == (32, 14)
    difference = compiled.float() - eager.float()
    assert torch.isfinite(difference).all()
    result = dict(max_abs=float(difference.abs().max()), rmse_all32=float(difference.square().mean().sqrt()),
                  rmse_first8=float(difference[:8].square().mean().sqrt()))
    assert result['max_abs'] <= .25 and result['rmse_all32'] <= .02, result
    return result


def install(policy):
    from runtime_no_coverage import ActionLoop, GraphLoop, adapt_infer
    from video_policy import PrefillGraph, PromptCache
    from model_io import counters
    assert (policy.action_horizon, policy.num_inference_steps, policy.replan_steps) == (32, 10, 8)
    assert policy.sigma_shift == 5. and policy.seed == 42
    assert policy.model.torch_dtype == torch.bfloat16
    assert torch.cuda.device_count() == 1 and 'H100' in torch.cuda.get_device_name(0)
    assert torch.backends.cudnn.version() == 90701
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import torch._dynamo.config as dynamo_config
    dynamo_config.cache_size_limit = 256
    dynamo_config.accumulated_cache_size_limit = 1024
    method, out = os.environ['SR_METHOD'], Path(os.environ['SR_OUTPUT'])
    model = policy.model
    model.mot._ab_selector = None
    model.mot._ab_query_collector = None
    native = model.infer_action
    identity = schedule_metadata(method)
    mask = fixed_schedule(method)
    loop = GraphLoop(ActionLoop(model, mask=mask, compiled=True))
    counter = CallCounter(mask)
    eager_loop = ActionLoop(model, mask=mask, observer=counter)
    # Both adapters must inspect the original bound method, before installing call.
    # Bind CG last because both generated methods dispatch via _audit_runner.
    eager_infer = adapt_infer(model, eager_loop)
    infer = adapt_infer(model, loop)
    video = PrefillGraph(model.mot.prefill_video_cache_tensor)
    model.mot.prefill_video_cache_tensor = video
    model.encode_prompt = PromptCache(model.encode_prompt)
    warmed = {}
    policy._sr_plans = []
    runtime = out / 'runtime' / str(uuid.uuid4())
    runtime.mkdir(parents=True)
    write(runtime / 'RUNTIME.json', dict(
        **identity, manifest_sha256=sha(ROOT / 'MANIFEST.json'),
        torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        gpu_inventory=subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.total',
                                              '--format=csv,noheader'], text=True).strip(),
        schedule_source=str(SCHEDULE_SOURCE), adapter_source_sha256=sha(Path(__file__)),
        action_backend='Whole-loop Compile+CUDA Graph; fixed explicit terminal97_no_coverage mask; per-chunk cache reset',
        video_backend='Fresh compiled video prefill per planning call; no cross-chunk reuse',
        consistency_gate=dict(max_abs=.25, rmse_all32=.02, source='Original action_residual audit execution tolerances',
                              interpretation='Backend consistency only, not a cache-quality threshold',
                              comparison='Same frozen terminal97_no_coverage action schedule, shared fresh compiled video prefill'),
        model_latency_scope='infer_action through CPU action return, includes graph copies; excludes preprocessing/setup/warmup',
        rollout_scope='Simulator/observations/video/preprocessing/warmup included; warmup recorded separately'))
    policy._sr_runtime_files = {str(runtime / 'RUNTIME.json'): sha(runtime / 'RUNTIME.json')}

    @functools.wraps(native)
    def call(*args, **kwargs):
        bound = inspect.signature(native).bind(*args, **kwargs)
        bound.apply_defaults()
        config = bound.arguments
        assert config['action_horizon'] == 32 and config['num_inference_steps'] == 10
        assert config['sigma_shift'] == 5. and not config['compile_action_infer']
        assert config['action_prior'] is None and config['start_sigma'] == 1. and config['seed'] == 42
        assert config['future_video_noise'] is None
        prompt, warmup_ms = config['prompt'], 0.
        if prompt not in warmed:
            torch.cuda.synchronize()
            started = time.perf_counter()
            counter.reset()
            try:
                model._audit_runner = eager_loop
                eager = eager_infer(*args, **kwargs)['action'].clone()
            finally:
                # Keep the installed model on CG even if the eager gate fails.
                model._audit_runner = loop
            actual_calls = counter.finish()
            assert actual_calls == identity['layer_calls']
            compiled = infer(*args, **kwargs)['action'].clone()
            difference = consistency_metrics(compiled, eager)
            assert torch.equal(compiled, infer(*args, **kwargs)['action']), 'CG repeated action changed'
            loop.allow_capture = False
            video.graph.allow_capture = False
            torch.cuda.synchronize()
            warmup_ms = (time.perf_counter() - started) * 1000
            gate_path = runtime / f'gate_{hashlib.sha256(str(prompt).encode()).hexdigest()}.json'
            write(gate_path, dict(passed=True, **identity, actual_eager_calls=actual_calls,
                                 eager_observed_positions=counter.visits, compiled_eager=difference,
                                 compiled_replay_exact=True, warmup_ms=warmup_ms))
            warmed[prompt] = (str(gate_path), sha(gate_path))
            print('POLICY_WARMED', method, len(warmed), round(warmup_ms), difference, flush=True)
        before = counters()
        torch.cuda.synchronize()
        started = time.perf_counter()
        result = infer(*args, **kwargs)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000
        assert torch.isfinite(result['action']).all() and before == counters(), 'Nonfinite action or rollout compilation'
        gate_path, gate_sha = warmed[prompt]
        row = dict(**identity, planning_index=policy.planning_calls, wall_ms=elapsed_ms, warmup_ms=warmup_ms,
                   warmup_gate_path=gate_path, warmup_gate_sha256=gate_sha,
                   action_sha256=hashlib.sha256(result['action'].float().numpy().tobytes()).hexdigest())
        image = config['input_image'].detach().float().cpu().numpy()
        proprio = config['proprio'].detach().float().cpu().numpy()
        row.update(action=result['action'].float().cpu().tolist(), proprio=proprio.tolist(),
            input_sha256=hashlib.sha256(image.tobytes()+proprio.tobytes()+str(prompt).encode()).hexdigest())
        policy._sr_plans.append(row)
        path = out / 'episodes' / f'{policy._sr_episode:04d}.plans.jsonl'
        with path.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        return result
    model.infer_action = call
