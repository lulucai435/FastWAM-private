"""Bounded four-state, zero-rollout one-pass future-KV audit.

Compare only within the same execution mode. Timing is prepared Video-DiT
prefill core (all transformer layers), excluding VAE/text/prepare/export/action.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from future_prior_probe import fixed_probe_noise
from validate_future_prior_probe import (
    CHECKPOINT_SHA256, STATS_SHA256, PRETRAINED_ASSETS, file_hash, write_json,
)

# Declared before released-model GPU measurements, never retuned automatically.
LIMITS = {"relative_l2": 0.01, "cosine_min": 0.9999, "action_rmse": 0.001}
REPLAY_SHA256 = "1204963f494864a1b50cacea65d2ce0145de56e3d9a9e1245d6e568d9e433b6b"


def metrics(actual, reference):
    actual = actual.detach().float().cpu().reshape(-1)
    reference = reference.detach().float().cpu().reshape(-1)
    delta = actual - reference
    return {"relative_l2": float(delta.norm() / reference.norm().clamp_min(1e-12)),
            "cosine_similarity": float(F.cosine_similarity(actual, reference, dim=0)),
            "max_abs_diff": float(delta.abs().max()),
            "mean_abs_diff": float(delta.abs().mean()),
            "rmse": float(delta.square().mean().sqrt()),
            "finite": bool(torch.isfinite(actual).all() and torch.isfinite(reference).all())}


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    return value


@contextmanager
def trace_calls(model, compiled):
    """Python-boundary tracing; no hooks inside compiled graphs or timing window."""
    if compiled:
        if not hasattr(model, "_prefill_video_cache_compiled"):
            model._prefill_video_cache_compiled = torch.compile(
                model.mot.prefill_video_cache_tensor, mode="reduce-overhead", fullgraph=True)
        if not hasattr(model, "_denoise_action_with_video_cache_compiled"):
            model._denoise_action_with_video_cache_compiled = torch.compile(
                model._denoise_action_with_video_cache, mode="reduce-overhead", fullgraph=True)
    owner = model if compiled else model.mot
    prefill_name = "_prefill_video_cache_compiled" if compiled else "prefill_video_cache_tensor"
    action_name = "_denoise_action_with_video_cache_compiled" if compiled else "_denoise_action_with_video_cache"
    prefill, action = getattr(owner, prefill_name), getattr(model, action_name)
    trace = {"prefill": [], "action": []}
    prepared = []

    def video(**kw):
        prepared.append(kw)
        count = kw["video_tokens"].shape[1]
        mask = kw["video_attention_mask"]
        frame = int(mask[0].sum().item())
        trace["prefill"].append({"tokens": count, "current_tokens": frame,
            "current_cannot_see_future": not bool(mask[:frame, frame:].any()),
            "future_can_see_all": bool(mask[frame:].all())})
        return prefill(**kw)

    def denoise(**kw):
        trace["action"].append({"key_shapes": [list(x.shape) for x in kw["video_cache_k"]],
                                "value_shapes": [list(x.shape) for x in kw["video_cache_v"]],
                                "mask_shape": list(kw["action_attention_mask"].shape)})
        return action(**kw)

    setattr(owner, prefill_name, video)
    setattr(model, action_name, denoise)
    try:
        yield trace, prepared
    finally:
        setattr(owner, prefill_name, prefill)
        setattr(model, action_name, action)


@torch.no_grad()
def audit_state(model, inference_kwargs, compiled):
    kwargs = dict(inference_kwargs, compile_action_infer=compiled, return_sampling_metadata=True)
    ordinary = model.infer_action(**kwargs)
    with trace_calls(model, compiled) as (baseline_trace, baseline_inputs):
        baseline = model.infer_action(**kwargs, return_video_probe_cache=True)
    cache = baseline["video_probe_cache"]
    tpf = int(cache["tokens_per_frame"])
    shape = list(cache["first_frame_latents"].shape)
    shape[2] = 2
    records, saved = [], None
    for seed in (71, 72):
        rng = torch.get_rng_state().clone()
        with trace_calls(model, compiled) as (trace, joint_inputs):
            joint = model.infer_action(**kwargs, return_video_probe_cache=True,
                                      future_video_noise=fixed_probe_noise(tuple(shape), seed))
        same_rng = torch.equal(rng, torch.get_rng_state())
        layers = [{"layer": layer, **{kind: metrics(joint["video_probe_cache"][kind][layer], cache[kind][layer])
                   for kind in ("video_k", "video_v")}} for layer in range(model.mot.num_layers)]
        action_diff = metrics(joint["action"], baseline["action"])
        current = joint["video_probe_cache"]
        checks = {
            "default_export_action_exact": torch.equal(ordinary["action"], baseline["action"]),
            "one_joint_prefill": len(trace["prefill"]) == 1 and trace["prefill"][0]["tokens"] == 3 * tpf,
            "mask_correct": all(r["current_cannot_see_future"] and r["future_can_see_all"] for r in trace["prefill"]),
            "action_only_current": len(trace["action"]) == 10 and all(
                all(s[1] == tpf for s in r["key_shapes"] + r["value_shapes"])
                and r["mask_shape"] == [32, tpf + 32] for r in trace["action"]),
            "conditioning_exact": all(torch.equal(cache[k], current[k]) for k in
                ("context", "context_mask", "video_context", "video_context_mask", "first_frame_latents")),
            "action_noise_exact": torch.equal(baseline["sampling"]["initial_noise"], joint["sampling"]["initial_noise"]),
            "global_cpu_rng_unchanged": same_rng,
            "current_kv_invariance": all(row[k]["finite"] and row[k]["relative_l2"] <= LIMITS["relative_l2"]
                and row[k]["cosine_similarity"] >= LIMITS["cosine_min"] for row in layers for k in ("video_k", "video_v")),
            "action_invariance": action_diff["finite"] and action_diff["rmse"] <= LIMITS["action_rmse"],
        }
        records.append({"future_noise_seed": seed, "layers": layers, "action": action_diff,
                        "checks": checks, "trace": trace, "passed": all(checks.values())})
        if seed == 71:
            saved = cpu_tree({"baseline_current": cache, "joint_current": current,
                              "future": joint["future_video_cache"], "baseline_action": baseline["action"],
                              "joint_action": joint["action"], "sampling": joint["sampling"]})
    return {"compiled": compiled, "baseline_trace": baseline_trace, "seeds": records,
            "passed": all(r["passed"] for r in records)}, saved, (baseline_inputs[0], joint_inputs[0])


@torch.no_grad()
def benchmark(model, inputs, compiled, repeats=30):
    fn = model._prefill_video_cache_compiled if compiled else model.mot.prefill_video_cache_tensor
    for _ in range(5):
        for kw in inputs:
            if compiled:
                torch.compiler.cudagraph_mark_step_begin()
            outputs = fn(**kw)
            del outputs
    torch.cuda.synchronize()
    from torch._dynamo.utils import counters
    before = int(counters["stats"].get("unique_graphs", 0))
    elapsed = [[], []]
    for i in range(repeats):
        for index in ((0, 1) if i % 2 == 0 else (1, 0)):
            if compiled:
                torch.compiler.cudagraph_mark_step_begin()
            torch.cuda.synchronize()
            start = time.perf_counter()
            outputs = fn(**inputs[index])
            torch.cuda.synchronize()
            elapsed[index].append((time.perf_counter() - start) * 1000)
            del outputs
    after = int(counters["stats"].get("unique_graphs", 0))
    rows = [{"mean_ms": float(np.mean(x)), "median_ms": float(np.median(x)),
             "p95_ms": float(np.percentile(x, 95)), "samples_ms": x} for x in elapsed]
    return {"definition": "prepared Video-DiT prefill core; excludes VAE/text/prepare/KV copies/export/Action-DiT",
            "warmup_pairs": 5, "measured_pairs": repeats, "current_only": rows[0], "joint": rows[1],
            "ratio_means": rows[1]["mean_ms"] / rows[0]["mean_ms"],
            "compile_graphs_delta": after - before, "passed": after == before}


def render_report(report):
    lines = ["# One-pass future-KV audit", "", f"Overall: {'PASS' if report['passed'] else 'FAIL'}.", "",
        "Four frozen control states (one per suite), two future-noise seeds, eager and compiled BF16 modes; no rollout.",
        "Compare within mode only; this does not establish SR or verifier utility.", "",
        "Implementation: `src/fastwam/models/wan22/fastwam.py` adds optional `future_video_noise`;",
        "`experiments/libero/audit_one_pass_future_kv.py` audits it; `tests/test_one_pass_future_kv.py` covers CPU structure.", "",
        "Latents: current `[1,48,1,14,28]`, joint `[1,48,3,14,28]`; 98 tokens/slot.",
        "Each of 30 layers exports K/V `[1,98,3072]` per slot. Native RoPE slots 0/1/2.",
        "Current timestep 0; future timesteps 1000 (sigma=1). Slot 1: +4,+8,+12,+16 actions; slot 2: +20,+24,+28,+32.",
        "First-frame-causal mask blocks current→future; both future slots may attend current AND each other.",
        "Action-DiT gets only 98 current keys/values, with a `[32,130]` mask; future KV is saved, never consumed by Action-DiT.",
        "Future KV is a noisy-input, single-forward representation, not a denoised future observation or prediction.", "",
        f"Predeclared per-layer K/V limits: relative L2 ≤ {LIMITS['relative_l2']}, cosine ≥ {LIMITS['cosine_min']}; action RMSE ≤ {LIMITS['action_rmse']}.", "",
        "| State | Mode | KV pass | Action RMSE (worst seed) | C_A ms | C_C ms | C_C/C_A |", "|---|---|---|---:|---:|---:|---:|"]
    for state in report["states"]:
        for mode in state["modes"]:
            timing = mode["timing"]
            lines.append(f"| {state['key']} | {'compiled' if mode['compiled'] else 'eager'} | "
                f"{all(s['checks']['current_kv_invariance'] for s in mode['seeds'])} | "
                f"{max(s['action']['rmse'] for s in mode['seeds']):.8f} | "
                f"{timing['current_only']['mean_ms']:.3f} | {timing['joint']['mean_ms']:.3f} | {timing['ratio_means']:.3f} |")
    lines += ["", "Timing: matched, synchronized prepared Video-DiT prefill core only, 5 warmup + 30 alternating pairs;",
              "excludes VAE/text/prepare/cache copying/export/action. No video output head is needed to construct KV.",
              "Per-layer relative L2, cosine, max/mean absolute difference and call traces: `RUN_RESULT.json`.",
              "Full current/future K/V and action tensors: per-state/mode `.pt` files (seed 71), SHA256 recorded in JSON.",
              "Serialization is round-trip checked. No classifier training, Dynamic-N change, H64 training, or environment steps."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-inputs", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one CUDA GPU is required")
    if file_hash(args.replay_inputs) != REPLAY_SHA256:
        raise ValueError("Replay metadata checksum mismatch")
    for path, digest in [(args.checkpoint, CHECKPOINT_SHA256), (args.stats, STATS_SHA256),
                         *[(args.checkpoint.parent / p, h) for p, h in PRETRAINED_ASSETS.items()]]:
        if file_hash(path) != digest:
            raise ValueError(f"Asset checksum mismatch: {path}")
    candidates = json.loads(args.replay_inputs.read_text())["states"]
    states = [s for s in candidates if s["key"][1:] == [0, 0, 0]]
    if len(states) != 4 or len({s["key"][0] for s in states}) != 4:
        raise ValueError("Expected one deterministic task0/episode0/plan0 state per suite")
    import hydra
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from eval_libero_single import (DEFAULT_PROMPT, _images_to_model_input, _load_model_checkpoint,
                                   load_dataset_stats_from_json, set_global_seed)
    root = Path(__file__).resolve().parents[2]
    with hydra.initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
        cfg = hydra.compose(config_name="sim_libero", overrides=[
            "task=libero_uncond_2cam224_1e-4", f"ckpt={args.checkpoint}",
            f"EVALUATION.dataset_stats_path={args.stats}", f"EVALUATION.output_dir={args.output}",
            "EVALUATION.sigma_shift=5.0", "EVALUATION.num_inference_steps=10",
            "EVALUATION.replan_steps=10", "AUDIT.enabled=false"])
    OmegaConf.save(cfg, args.output / "config.yaml", resolve=True)
    set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    _load_model_checkpoint(model, str(args.checkpoint))
    model = model.to("cuda").eval()
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(args.stats)))
    report = {"kind": "one_pass_future_kv_audit", "thresholds": LIMITS, "states": [], "rollouts": 0,
              "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
              "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
              "replay_sha256": REPLAY_SHA256, "checkpoint_sha256": CHECKPOINT_SHA256,
              "stats_sha256": STATS_SHA256, "pretrained_assets": PRETRAINED_ASSETS}
    write_json(args.output / "runtime.json", report)
    for state in states:
        path = args.replay_inputs.parent / state["observation_file"]
        if file_hash(path) != state["observation_sha256"]:
            raise ValueError("Frozen observation checksum mismatch")
        with np.load(path, allow_pickle=False) as data:
            images = {k.removeprefix("image_"): data[k].copy() for k in data.files if k.startswith("image_")}
            proprio = torch.from_numpy(data["normalized_proprio"].copy())
        h, w = map(int, cfg.data.train.video_size)
        image = _images_to_model_input(images, cfg, processor, w, h, "cuda", model.torch_dtype)
        kwargs = dict(prompt=DEFAULT_PROMPT.format(task=state["instruction"]), input_image=image,
                      proprio=proprio, action_horizon=32, num_inference_steps=10, sigma_shift=5,
                      seed=42, rand_device="cpu", tiled=False)
        row = {"key": state["key"], "observation_sha256": state["observation_sha256"], "modes": []}
        for compiled in (False, True):
            print(f"AUDIT {state['key']} compiled={compiled}", flush=True)
            result, tensors, timing_inputs = audit_state(model, kwargs, compiled)
            # Fail closed if the report's released-model shape assumptions do not hold.
            assert tensors["baseline_current"]["first_frame_latents"].shape == (1, 48, 1, 14, 28)
            assert len(tensors["future"]["slots"][0]["video_k"]) == 30
            assert all(k.shape == (1, 98, 3072) for slot in tensors["future"]["slots"]
                       for name in ("video_k", "video_v") for k in slot[name])
            result["timing"] = benchmark(model, timing_inputs, compiled)
            filename = f"{state['key'][0]}_compiled_{int(compiled)}.pt"
            torch.save(tensors, args.output / filename)
            loaded = torch.load(args.output / filename, map_location="cpu", weights_only=True)
            exact = all(torch.equal(a, b) for sa, sb in zip(tensors["future"]["slots"], loaded["future"]["slots"])
                        for name in ("video_k", "video_v") for a, b in zip(sa[name], sb[name]))
            result.update(tensor_file=filename, tensor_sha256=file_hash(args.output / filename), serialization_exact=exact)
            result["passed"] &= exact and result["timing"]["passed"]
            row["modes"].append(result)
            del tensors, loaded, timing_inputs
            print(json.dumps({"compiled": compiled, "passed": result["passed"], "tensor_file": filename}), flush=True)
        report["states"].append(row)
        write_json(args.output / "PARTIAL_RESULT.json", report)
    report["passed"] = all(m["passed"] for s in report["states"] for m in s["modes"])
    write_json(args.output / "RUN_RESULT.json", report)
    (args.output / "RESULTS.md").write_text(render_report(report))
    if not report["passed"]:
        raise RuntimeError("Audit failed; inspect per-layer results; do not retune thresholds")
    write_json(args.output / "COMPLETE.json", {"passed": True, "result_sha256": file_hash(args.output / "RUN_RESULT.json")})


if __name__ == "__main__":
    main()
