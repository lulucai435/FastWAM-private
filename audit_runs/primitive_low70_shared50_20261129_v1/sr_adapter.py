"""Instrument native inference with a causal primitive selector and matched prefix checks."""
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import time
import uuid
import torch
from common import write, sha
from prefix import verify_control_prefix
from reference_adapter import array, capture_rng, json_snapshot, restore_rng, seed_scene
def install(policy):
    from runtime import adapt_infer
    from primitive_router import Router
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
    write(runtime / 'RUNTIME.json', dict(manifest_sha256=sha(Path(__file__).with_name('manifest.sha256')),
        torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        gpu_inventory=subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.total', '--format=csv,noheader'],
            text=True).strip(),
        backend='One compiled ACS graph per unique mask digest, one selected mask per scored plan',
        selector='Online primitive interval with shared 70 and 97 masks',
        plan_timing='selection_and_model_ms includes the selector and synchronized action inference',
        rollout_timing='Includes simulator, observation rendering, warmup and diagnostic serialization',
        study='Paired fixed70 and progress-triggered upgrades to 97 across four native tasks'))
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
        assert router.pending_decision is None
        index = policy.planning_calls
        started = time.perf_counter()
        decision = policy._sr_controller.decide(index)
        controller_ms = (time.perf_counter()-started)*1000
        router.prepare_decision(index, decision)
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
        image = array(params['input_image'])
        proprio = array(params['proprio'])
        assert action.shape[-2] == policy.action_horizon
        executed_hash = hashlib.sha256(action[..., :policy.replan_steps, :].tobytes()).hexdigest()
        action_hash = hashlib.sha256(action.tobytes()).hexdigest()
        input_hash = hashlib.sha256(image.tobytes() + proprio.tobytes() + str(prompt).encode()).hexdigest()
        assert router.last['plan_index'] == index and router.last['decision'] == decision
        prefix = verify_control_prefix(
            policy._sr_control97, policy._sr_diverged, index, router.last['mask_sha256'],
            input_hash, action_hash, executed_hash)
        gate, digest = warmed[prompt]
        row = dict(**router.last, planning_index=index, wall_ms=elapsed, inference_ms=elapsed,
                   selector_ms=controller_ms, selection_and_model_ms=elapsed + controller_ms,
                   controller_ms=controller_ms, diagnostic_state_used_for_decision=decision["policy"] != "fixed70",
                   **prefix,
                   warmup_ms=warmup_ms, warmup_gate_path=gate, warmup_gate_sha256=digest,
                   action_sha256=action_hash, executed_prefix_action_sha256=executed_hash, input_sha256=input_hash,
                   action=action.tolist(), proprio=proprio.tolist())
        row.update(input_dtypes={key: str(params[key].dtype) for key in ('input_image', 'proprio')},
                   diagnostic_io_ms=(time.perf_counter() - diagnostic_started) * 1000)
        policy._sr_plans.append(row)
        with (out / 'episodes' / f'{policy._sr_episode:04d}.plans.jsonl').open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        policy._sr_diverged = policy._sr_diverged or row['executed_prefix_changed'] is True
        return result

    model.infer_action = call
