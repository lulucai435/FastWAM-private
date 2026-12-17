"""Gate A: production compiled-policy latency on twelve frozen LIBERO states.

No simulator is constructed and no Action-DiT observer is installed.  The only
policy adapter supplies each state's archived initial noise to the unchanged
production entry point.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import inspect
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent.parent
V2 = AUDIT / "action_head_interaction_20260927_v2" / "frozen_v2_fix1"
V1 = AUDIT / "action_video_heads_20260926_v1" / "results_v1" / "states"
SOURCE = HERE.parent / "source_v3_fix1"
ASSETS = AUDIT / "fixed_n_closed_loop_20260917_assets"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def selected_states() -> tuple[dict, list[dict]]:
    catalog = json.loads((V2 / "INPUTS.json").read_text())
    assert digest(V2 / "INPUTS.json") == digest(HERE / "INPUTS.json")
    assert len(catalog["states"]) == 108
    groups: dict[tuple[str, int], list[dict]] = {}
    for state in catalog["states"]:
        if state["key"][2] == 0:
            groups.setdefault(tuple(state["key"][:2]), []).append(state)
    assert len(groups) == 12 and all(len(g) == 3 for g in groups.values())
    states = [sorted(g, key=lambda s: s["key"][3])[1] for _, g in sorted(groups.items())]
    assert len(states) == 12 and len({s["key"][0] for s in states}) == 4
    for s in states:
        assert digest(Path(s["file"])) == s["observation_sha256"]
    return catalog, states


def replay_observation(data: np.lib.npyio.NpzFile) -> dict:
    """Invert the saved axis-angle to simulator-format fields, as in the v1 replay."""
    raw = np.asarray(data["raw_proprio"], dtype=np.float32)
    axis_angle = raw[3:6].astype(np.float64)
    angle = np.linalg.norm(axis_angle)
    xyz = axis_angle * (np.sin(angle / 2) / angle) if angle else np.zeros(3)
    return dict(
        agentview_image=np.ascontiguousarray(data["image_image"][::-1, ::-1]),
        robot0_eye_in_hand_image=np.ascontiguousarray(data["image_wrist_image"][::-1, ::-1]),
        robot0_eef_pos=raw[:3].copy(),
        robot0_eef_quat=np.r_[xyz, np.cos(angle / 2)],
        robot0_gripper_qpos=raw[6:].copy(),
    )


def percentile(values: list[float]) -> dict:
    a = np.asarray(values, dtype=np.float64)
    return dict(n=len(a), median=float(np.median(a)), p90=float(np.percentile(a, 90)),
                minimum=float(a.min()), maximum=float(a.max()))


def compile_count() -> int:
    from torch._dynamo.utils import counters
    return int(counters["stats"]["unique_graphs"])


def load_state(evaluator, processor, state):
    with np.load(state["file"], allow_pickle=False) as data:
        obs = replay_observation(data)
        assert np.array_equal(evaluator._extract_sim_state(obs), data["raw_proprio"])
        norm = evaluator._normalize_proprio(data["raw_proprio"], processor)
        assert np.array_equal(norm.cpu().numpy(), data["normalized_proprio"])
    noise = torch.as_tensor(state["expected"]["initial_noise"], dtype=torch.float32).clone()
    assert noise.shape == (32, 7)
    return obs, noise


def call_policy(evaluator, model, processor, cfg, state, obs, noise):
    """Call the existing policy interface with fixed archived noise."""
    original = model.infer_action
    captured: list[dict] = []

    @functools.wraps(original)
    def inject_noise(*args, **kwargs):
        assert "initial_noise" not in kwargs
        kwargs["initial_noise"] = noise
        result = original(*args, **kwargs)
        captured.append(result)
        return result

    model.infer_action = inject_noise
    try:
        action, _images, _video, _audit = evaluator._predict_action_chunk(
            obs=obs, task_description=state["instruction"], model=model,
            processor=processor, cfg=cfg, action_horizon=32,
            input_w=int(cfg.data.train.video_size[1]),
            input_h=int(cfg.data.train.video_size[0]), model_device="cuda")
    finally:
        model.infer_action = original
    assert len(captured) == 1 and action.shape == (32, 7)
    return action, captured[0]["action"].detach().cpu().numpy()


def denoise_kwargs(evaluator, model, processor, cfg, state, obs, noise):
    image, proprio, _ = evaluator._obs_to_model_input(
        obs, cfg, processor, int(cfg.data.train.video_size[1]),
        int(cfg.data.train.video_size[0]), "cuda", model.torch_dtype)
    return dict(prompt=evaluator.DEFAULT_PROMPT.format(task=state["instruction"]),
                input_image=image, proprio=proprio, action_horizon=32,
                negative_prompt=str(cfg.EVALUATION.negative_prompt),
                text_cfg_scale=float(cfg.EVALUATION.text_cfg_scale),
                num_inference_steps=10, sigma_shift=5.0, seed=None,
                rand_device="cpu", tiled=False, initial_noise=noise,
                compile_action_infer=True, return_sampling_metadata=True)


def time_denoising(model, kwargs: dict) -> dict:
    """Time N=10 after fixed-condition prefill, including scheduler steps.

    A single synchronization at the first denoise boundary excludes all earlier
    work.  The final synchronization includes the final scheduler update.  No
    per-step synchronization is added.
    """
    original_denoise = model._denoise_action_with_video_cache_compiled
    original_step = model.infer_action_scheduler.step
    state = dict(calls=0)
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    @functools.wraps(original_denoise)
    def timed_denoise(*args, **kwargs):
        if state["calls"] == 0:
            torch.cuda.synchronize()
            state["start"] = time.perf_counter()
            begin.record()
        return original_denoise(*args, **kwargs)

    @functools.wraps(original_step)
    def timed_step(*args, **kwargs):
        result = original_step(*args, **kwargs)
        state["calls"] += 1
        if state["calls"] == 10:
            end.record()
            torch.cuda.synchronize()
            state["wall"] = time.perf_counter() - state["start"]
        return result

    model._denoise_action_with_video_cache_compiled = timed_denoise
    model.infer_action_scheduler.step = timed_step
    try:
        result = model.infer_action(**kwargs)
    finally:
        model._denoise_action_with_video_cache_compiled = original_denoise
        model.infer_action_scheduler.step = original_step
    assert state["calls"] == 10 and result["sampling"]["actual_nfe"] == 10
    return dict(wall_seconds=float(state["wall"]), gpu_stream_seconds=float(begin.elapsed_time(end) / 1000),
                normalized_action=result["action"].detach().cpu().numpy())


def profiler_diagnostic(evaluator, model, processor, cfg, prepared, output):
    from torch.profiler import ProfilerActivity, profile
    rows = []
    for state, obs, noise in prepared[::3]:
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                     record_shapes=False, profile_memory=True) as prof:
            call_policy(evaluator, model, processor, cfg, state, obs, noise)
            torch.cuda.synchronize()
        ops = []
        for event in prof.key_averages(group_by_input_shape=True):
            ops.append(dict(name=event.key, count=int(event.count),
                            input_shapes=event.input_shapes,
                            self_device_us=float(getattr(event, "self_device_time_total", 0)),
                            device_total_us=float(getattr(event, "device_time_total", 0)),
                            self_cpu_us=float(event.self_cpu_time_total)))
        rows.append(dict(state_id=state["id"], suite=state["key"][0], ops=ops))
    write(output / "baseline_profile" / "profiler_ops.json", rows)
    # Only exclusive device time is summed. Parent/child device totals must
    # never be added together.  Unknown compiled kernels remain unclassified.
    diag = []
    for row in rows:
        total = sum(e["self_device_us"] for e in row["ops"])
        sdpa_ops = [e for e in row["ops"] if "scaled_dot_product" in e["name"].lower()
                    and not e["name"].endswith("scaled_dot_product_attention")]
        attention = sum(e["self_device_us"] for e in sdpa_ops)
        target = [e for e in sdpa_ops if [1, 24, 32, 128] in e["input_shapes"]
                  and [1, 24, 130, 128] in e["input_shapes"]]
        target_us = sum(e["self_device_us"] for e in target)
        target_calls = sum(e["count"] for e in target)
        diag.append(dict(state_id=row["state_id"], total_exclusive_device_us=total,
                         identified_sdpa_exclusive_device_us=attention,
                         action_mixed_sdpa_exclusive_device_us=target_us,
                         action_mixed_sdpa_calls=target_calls,
                         target_attribution_complete=(target_calls == 300 and target_us > 0 and total > 0),
                         identified_fraction=attention / total if total > 0 else None,
                         attribution="Action mixed attention identified by [1,24,32,128] Q and [1,24,130,128] K/V; require exactly 300 calls"))
    write(output / "baseline_profile" / "profiler_attribution.json", diag)
    return diag


def scope_diagnostic(evaluator, model, processor, cfg, state, obs, noise):
    """Synchronised, disjoint Python-boundary scopes; diagnostic only."""
    originals = [
        (evaluator, "_obs_to_model_input", evaluator._obs_to_model_input, "preprocess_transfer"),
        (model, "_encode_input_image_latents_tensor", model._encode_input_image_latents_tensor, "vae_encode"),
        (model, "encode_prompt", model.encode_prompt, "text_encode"),
        (model, "_prefill_video_cache_compiled", model._prefill_video_cache_compiled, "video_dit_prefill"),
        (evaluator, "_normalized_action_to_execution", evaluator._normalized_action_to_execution, "postprocess"),
    ]
    measured: dict[str, float] = {}
    denoise = model._denoise_action_with_video_cache_compiled
    scheduler = model.infer_action_scheduler.step
    calls = 0

    for owner, name, original, label in originals:
        @functools.wraps(original)
        def timed(*args, __original=original, __label=label, **kwargs):
            torch.cuda.synchronize()
            started = time.perf_counter()
            result = __original(*args, **kwargs)
            torch.cuda.synchronize()
            measured[__label] = measured.get(__label, 0.) + time.perf_counter() - started
            return result
        setattr(owner, name, timed)

    @functools.wraps(denoise)
    def timed_denoise(*args, **kwargs):
        nonlocal calls
        if calls == 0:
            torch.cuda.synchronize()
            measured["denoise_start"] = time.perf_counter()
        return denoise(*args, **kwargs)

    @functools.wraps(scheduler)
    def timed_step(*args, **kwargs):
        nonlocal calls
        result = scheduler(*args, **kwargs)
        calls += 1
        if calls == 10:
            torch.cuda.synchronize()
            measured["denoising_scheduler"] = time.perf_counter() - measured.pop("denoise_start")
        return result

    model._denoise_action_with_video_cache_compiled = timed_denoise
    model.infer_action_scheduler.step = timed_step
    try:
        torch.cuda.synchronize()
        started = time.perf_counter()
        call_policy(evaluator, model, processor, cfg, state, obs, noise)
        torch.cuda.synchronize()
        total = time.perf_counter() - started
    finally:
        for owner, name, original, _ in originals:
            setattr(owner, name, original)
        model._denoise_action_with_video_cache_compiled = denoise
        model.infer_action_scheduler.step = scheduler
    assert calls == 10
    named = sum(measured.values())
    assert named <= total + 1e-3, (named, total)
    return dict(state_id=state["id"], total_diagnostic_wall_seconds=total,
                disjoint_scope_seconds=measured,
                other_seconds=max(0., total - named),
                note="Synchronisation and Python wrappers add overhead; do not use these numbers as formal latency or sum with profiler op times")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    assert not (output / "GATE_A_COMPLETE.json").exists()
    frozen_manifest = json.loads((HERE / "MANIFEST.json").read_text())
    for entry in frozen_manifest["files"]:
        assert digest(HERE / entry["path"]) == entry["sha256"], entry["path"]
    source_manifest = json.loads((SOURCE / "SOURCE_MANIFEST.json").read_text())
    assert len(source_manifest["files"]) == 214
    for entry in source_manifest["files"]:
        assert digest(SOURCE / entry["path"]) == entry["sha256"], entry["path"]
    catalog, states = selected_states()
    from validate_future_prior_probe import CHECKPOINT_SHA256, STATS_SHA256
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import eval_libero_single as evaluator

    def no_environment(*_args, **_kwargs):
        raise RuntimeError("Environment execution forbidden")
    evaluator.get_libero_env = no_environment
    evaluator.run_single_episode = no_environment
    checkpoint = ASSETS / "libero_uncond_2cam224.pt"
    stats = ASSETS / "libero_uncond_2cam224_dataset_stats.json"
    assert digest(checkpoint) == CHECKPOINT_SHA256
    assert digest(stats) == STATS_SHA256
    with initialize_config_dir(config_dir=str(SOURCE / "configs"), version_base=None):
        cfg = compose(config_name="sim_libero", overrides=[
            "task=libero_uncond_2cam224_1e-4", f"ckpt={checkpoint}",
            f"EVALUATION.dataset_stats_path={stats}",
            f"EVALUATION.output_dir={output}",
            "EVALUATION.num_inference_steps=10", "EVALUATION.sigma_shift=5.0",
            "EVALUATION.visualize_future_video=false", "AUDIT.enabled=false",
            "FUTURE_PRIOR.enabled=false"])
    assert cfg.EVALUATION.compile_action_infer is True
    assert int(cfg.EVALUATION.replan_steps) == 10
    assert bool(cfg.EVALUATION.binarize_gripper)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(8)
    evaluator.set_global_seed(42, get_worker_init_fn=False)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    evaluator._load_model_checkpoint(model, str(checkpoint))
    model = model.to("cuda").eval()
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(evaluator.load_dataset_stats_from_json(str(stats)))
    assert (model.mot.num_layers, model.mot.num_heads, model.mot.attn_head_dim) == (30, 24, 128)
    assert int(cfg.EVALUATION.replan_steps) <= 32
    output.mkdir(parents=True, exist_ok=True)
    (output / "baseline_profile").mkdir(exist_ok=True)
    OmegaConf.save(cfg, output / "config.yaml", resolve=True)
    prepared = [(state, *load_state(evaluator, processor, state)) for state in states]
    write(output / "manifest.json", dict(
        source_commit=json.loads((SOURCE / "SOURCE_MANIFEST.json").read_text())["base_commit"],
        source_manifest_sha256=digest(SOURCE / "SOURCE_MANIFEST.json"),
        input_sha256=digest(V2 / "INPUTS.json"), checkpoint_sha256=CHECKPOINT_SHA256,
        stats_sha256=STATS_SHA256, protocol_sha256=digest(HERE / "PROTOCOL.md"),
        harness_sha256=digest(HERE / "MANIFEST.json"),
        torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
        production_compile=True, dtype=str(model.torch_dtype),
        replan_steps=int(cfg.EVALUATION.replan_steps), action_horizon=32,
        num_inference_steps=10, sigma_shift=5.0, state_ids=[s["id"] for s in states]))

    # First compile, then warm every prompt/shape.  A later stable pass ensures
    # that the measured set does not silently contain a fresh compilation.
    warm_rows = []
    for round_index in range(20):
        before = compile_count()
        for state, obs, noise in prepared:
            torch.cuda.synchronize()
            call_policy(evaluator, model, processor, cfg, state, obs, noise)
            torch.cuda.synchronize()
        after = compile_count()
        warm_rows.append(dict(round=round_index, graphs_before=before, graphs_after=after))
        print("GATE_A_WARM", round_index, before, after, flush=True)
        if round_index >= 9 and before == after and warm_rows[-2]["graphs_before"] == warm_rows[-2]["graphs_after"]:
            break
    assert len(warm_rows) >= 10 and warm_rows[-1]["graphs_before"] == warm_rows[-1]["graphs_after"]
    write(output / "baseline_profile" / "warmup.json", warm_rows)

    timed_graphs_before = compile_count()
    records = []
    for repeat in range(3):
        for state, obs, noise in prepared:
            torch.cuda.synchronize()
            start = time.perf_counter()
            executed, normalized = call_policy(evaluator, model, processor, cfg, state, obs, noise)
            torch.cuda.synchronize()
            policy_seconds = time.perf_counter() - start
            with np.load(V1 / f"{state['id']:04d}.npz", allow_pickle=False) as archive:
                assert np.array_equal(normalized, archive["compiled"]), state["id"]
            records.append(dict(state_id=state["id"], key=state["key"], repeat=repeat,
                                policy_seconds=policy_seconds,
                                normalized_action_sha256=hashlib.sha256(normalized.tobytes()).hexdigest(),
                                executed_action_sha256=hashlib.sha256(executed.tobytes()).hexdigest()))
            print("GATE_A_POLICY", state["id"], repeat, round(policy_seconds, 5), flush=True)
    assert compile_count() == timed_graphs_before, "Production timing included a recompile"
    write(output / "baseline_profile" / "policy_calls.json", records)

    denoise_rows = []
    for repeat in range(3):
        for state, obs, noise in prepared:
            kw = denoise_kwargs(evaluator, model, processor, cfg, state, obs, noise)
            result = time_denoising(model, kw)
            with np.load(V1 / f"{state['id']:04d}.npz", allow_pickle=False) as archive:
                assert np.array_equal(result["normalized_action"], archive["compiled"]), state["id"]
            denoise_rows.append(dict(state_id=state["id"], key=state["key"], repeat=repeat,
                                     wall_seconds=result["wall_seconds"],
                                     gpu_stream_seconds=result["gpu_stream_seconds"]))
            print("GATE_A_DENOISE", state["id"], repeat, round(result["wall_seconds"], 5), flush=True)
    assert compile_count() == timed_graphs_before, "Denoising timing included a recompile"
    write(output / "baseline_profile" / "denoise_calls.json", denoise_rows)

    attribution = profiler_diagnostic(evaluator, model, processor, cfg, prepared, output)
    scopes = [scope_diagnostic(evaluator, model, processor, cfg, *item)
              for item in prepared[::3]]
    write(output / "baseline_profile" / "diagnostic_scopes.json", scopes)
    for row in attribution:
        state_policy = [x["policy_seconds"] for x in records if x["state_id"] == row["state_id"]]
        state_median = float(np.median(state_policy))
        row["policy_median_seconds"] = state_median
        if row["target_attribution_complete"]:
            fraction = row["action_mixed_sdpa_exclusive_device_us"] / (1e6 * state_median)
            row["target_fraction_of_policy"] = fraction
            row["ideal_speedup_if_target_eliminated"] = 1 / (1 - fraction) if 0 <= fraction < 1 else None
            row["below_1_05_screen"] = (fraction < 1 - 1 / 1.05)
        else:
            row["target_fraction_of_policy"] = None
            row["ideal_speedup_if_target_eliminated"] = None
            row["below_1_05_screen"] = None
    write(output / "baseline_profile" / "profiler_attribution.json", attribution)
    summary = dict(status="complete", states=12, warmup_rounds=len(warm_rows),
                   timed_calls_per_state=3, timed_policy_calls=36, timed_denoise_calls=36,
                   policy=percentile([r["policy_seconds"] for r in records]),
                   denoise_wall=percentile([r["wall_seconds"] for r in denoise_rows]),
                   denoise_gpu_stream=percentile([r["gpu_stream_seconds"] for r in denoise_rows]),
                   compile_graphs_after_warmup=timed_graphs_before,
                   compile_graphs_after_timing=compile_count(),
                   profiler_attribution=attribution,
                   diagnostic_scope_state_ids=[row["state_id"] for row in scopes],
                   peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                   note="Profiler attribution is diagnostic and excluded from formal timing; SDPA attribution is not assumed to identify only Action mixed attention.")
    write(output / "baseline_profile" / "summary.json", summary)
    write(output / "GATE_A_COMPLETE.json", dict(status="complete", summary_sha256=digest(output / "baseline_profile" / "summary.json")))
    print("GATE_A_COMPLETE", json.dumps(summary["policy"]), flush=True)


if __name__ == "__main__":
    main()
