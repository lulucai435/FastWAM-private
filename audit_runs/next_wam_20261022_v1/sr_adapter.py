"""Opt-in runtime for six paired RoboTwin smoke rollouts."""
import functools
import hashlib
import inspect
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def seed_scene():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)


def check_scene(env, instruction, scene_seed):
    obs = env.get_obs()
    arrays = {k: obs['observation'][k]['rgb'] for k in
              ('head_camera', 'left_camera', 'right_camera')}
    arrays['proprio'] = obs['joint_action']['vector']
    record = {'instruction': instruction, 'scene_seed': scene_seed,
              'hashes': {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
                         for k, v in arrays.items()},
              'actors': [{'name': a.get_name(), 'p': a.get_pose().p.tolist(),
                          'q': a.get_pose().q.tolist()} for a in env.scene.get_all_actors()]}
    path = Path(os.environ['SR_ATTEMPT']) / 'pairs' / (os.environ['SR_TASK'] + '.json')
    if os.environ['SR_METHOD'] == 'native_full':
        if path.exists():
            raise RuntimeError('Canonical scene already exists')
        write(path, record)
    elif json.loads(path.read_text()) != record:
        raise RuntimeError('Initial observation/scene/instruction differs from native Full')
    print('PAIRED_SCENE_VERIFIED', os.environ['SR_TASK'], os.environ['SR_METHOD'], flush=True)


def record_episode(env, success, seed, model):
    output = Path(os.environ['SR_OUTPUT'])
    write(output / 'episode.json', dict(task=os.environ['SR_TASK'],
          method=os.environ['SR_METHOD'], success=bool(success), scene_seed=seed,
          steps=int(env.take_action_cnt), replans=int(model.planning_calls),
          condition='demo_clean', instruction_type='unseen', H=32, N=10,
          replan_steps=8, sigma_shift=5., smoke_only=True))


def install(policy):
    from runtime import ActionLoop, GraphLoop, adapt_infer
    from protocol import load_schedule
    from experiment import WHOLE
    from video_policy import PrefillGraph, PromptCache
    from model_io import counters

    assert (policy.action_horizon, policy.num_inference_steps, policy.replan_steps) == (32, 10, 8)
    assert policy.sigma_shift == 5. and policy.seed == 42
    assert policy.model.torch_dtype == torch.bfloat16
    assert torch.backends.cudnn.version() == 90701
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import torch._dynamo.config as dc
    dc.cache_size_limit = 64
    dc.accumulated_cache_size_limit = 256
    model = policy.model
    model.mot._ab_selector = None
    model.mot._ab_query_collector = None
    native = model.infer_action
    method = os.environ['SR_METHOD']
    graph = video = None
    infer = native
    if method != 'native_full':
        mask = load_schedule(WHOLE)[0] if method == 'global50_cg' else None
        assert method in ('global50_cg', 'full_cg')
        graph = GraphLoop(ActionLoop(model, mask=mask, compiled=True))
        infer = adapt_infer(model, graph)
        video = PrefillGraph(model.mot.prefill_video_cache_tensor)
        model.mot.prefill_video_cache_tensor = video
        model.encode_prompt = PromptCache(model.encode_prompt)
    first = True
    output = Path(os.environ['SR_OUTPUT'])

    @functools.wraps(native)
    def call(*args, **kwargs):
        nonlocal first
        bound = inspect.signature(native).bind(*args, **kwargs)
        bound.apply_defaults()
        cfg = bound.arguments
        assert cfg['action_horizon'] == 32 and cfg['num_inference_steps'] == 10
        assert cfg['sigma_shift'] == 5. and not cfg['compile_action_infer']
        assert cfg['action_prior'] is None and cfg['start_sigma'] == 1.
        assert cfg['future_video_noise'] is None
        warmup_ms = 0.
        if first:
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(3):
                infer(*args, **kwargs)
            torch.cuda.synchronize()
            warmup_ms = (time.perf_counter() - start) * 1000
            if graph:
                graph.allow_capture = False
                video.graph.allow_capture = False
            first = False
        before = counters()
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = infer(*args, **kwargs)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        assert torch.isfinite(result['action']).all()
        assert before == counters(), 'Unexpected compilation during rollout'
        with (output / 'inference.jsonl').open('a') as f:
            f.write(json.dumps(dict(wall_ms=elapsed, first_call_warmup_ms=warmup_ms,
                                   action_captures=graph.capture_count if graph else 0,
                                   video_captures=video.graph.capture_count if video else 0)) + '\n')
        return result

    model.infer_action = call

