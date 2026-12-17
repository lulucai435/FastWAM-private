"""One frozen-state implementation validation, NOT an Experiment-B residual audit."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from future_prior_probe import PROBE_SEEDS, fixed_probe_noise, probe_native_future_slot, require_native_replan_alignment


CHECKPOINT_SHA256 = "1000437cfcf55c000094f79a2600634c502bcb5b492476b94bf8509883a49579"
STATS_SHA256 = "30f81ad7d5076e97323e3328bce003e01a04cb21327b5bacd21bb72846768638"
PRETRAINED_ASSETS = {
    "models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors":
        "d92de679881d38af9c89eff7bb1b6d6c9d96cb2b69831e4027e9ecabdd38eb23",
    "models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors":
        "0e913a2ca571c75fcb63385a8edadcca73454af5842596cb1ad11e4142590996",
}
# Fixed before any GPU result. Failure must be investigated, not silently retuned.
VELOCITY_RELATIVE_L2_LIMIT = 0.02
VELOCITY_MAX_ABS_LIMIT = 0.25
LOGGED_ACTION_RMSE_LIMIT = 0.001


def file_hash(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def tensor_hash(values) -> str:
    result = hashlib.sha256()
    for tensor in values:
        result.update(str((tuple(tensor.shape), str(tensor.dtype))).encode())
        result.update(tensor.detach().float().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def difference(actual, reference) -> dict:
    actual, reference = actual.detach().float().cpu(), reference.detach().float().cpu()
    delta = actual - reference
    return {"rmse": float(delta.square().mean().sqrt()), "max_abs": float(delta.abs().max()),
            "relative_l2": float(delta.norm() / reference.norm().clamp_min(1e-8)),
            "finite": bool(torch.isfinite(actual).all() and torch.isfinite(reference).all())}


@contextmanager
def forbid_observation_recompute(model):
    saved = []

    def forbidden(*args, **kwargs):
        raise RuntimeError("Probe/reference must not recompute the observation VAE/prefill")

    names = [(model, "_encode_input_image_latents_tensor"),
             (model.mot, "prefill_video_cache_tensor"),
             (model.mot, "prefill_video_cache_tensor_with_pooled_features"),
             (model, "_prefill_video_cache_compiled"), (model, "_prefill_video_features_compiled")]
    if hasattr(model.vae, "model"):
        names.append((model.vae.model, "encode"))
    try:
        for owner, name in names:
            if hasattr(owner, name):
                saved.append((owner, name, getattr(owner, name)))
                setattr(owner, name, forbidden)
        yield
    finally:
        for owner, name, original in reversed(saved):
            setattr(owner, name, original)


@torch.no_grad()
def validate_mode(model, inference_kwargs: dict, logged_action: torch.Tensor, *, compiled: bool,
                  same_mode_reference: torch.Tensor | None = None) -> tuple[dict, dict]:
    kwargs = dict(inference_kwargs, compile_action_infer=compiled, return_sampling_metadata=True)
    ordinary = model.infer_action(**kwargs)
    exported = model.infer_action(**kwargs, return_video_probe_cache=True)
    cache = exported["video_probe_cache"]
    keys = cache["video_k"] + cache["video_v"]
    before_hash = tensor_hash(keys)
    conditioning = [cache[name] for name in (
        "video_context", "video_context_mask", "context", "context_mask", "first_frame_latents")]
    before_conditioning = tensor_hash(conditioning)
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state_all() if cache["first_frame_latents"].is_cuda else []
    phase = ["probe"]
    calls = {name: {kind: [] for kind in ("video_queries", "action_queries", "video_heads", "text_embedding")}
             for name in ("probe", "reference")}
    handles = []

    def hook(kind):
        def record(module, args, output):
            calls[phase[0]][kind].append(int(args[0].shape[1]))
        return record

    for block in model.video_expert.blocks:
        handles.append(block.self_attn.q.register_forward_hook(hook("video_queries")))
    for block in model.action_expert.blocks:
        handles.append(block.self_attn.q.register_forward_hook(hook("action_queries")))
    handles.append(model.video_expert.head.register_forward_hook(hook("video_heads")))
    handles.append(model.video_expert.text_embedding.register_forward_hook(hook("text_embedding")))
    rows, arrays = [], {}
    try:
        with forbid_observation_recompute(model):
            for seed in PROBE_SEEDS:
                noise = fixed_probe_noise(tuple(cache["first_frame_latents"].shape), seed)
                phase[0] = "probe"
                probe = probe_native_future_slot(model, cache, noise)
                phase[0] = "reference"
                noisy_slot = noise.to(cache["first_frame_latents"])
                reference = model.video_expert(
                    x=torch.cat([cache["first_frame_latents"], noisy_slot], dim=2),
                    timestep=noisy_slot.new_tensor([model.infer_video_scheduler.num_train_timesteps]),
                    context=cache["context"], context_mask=cache["context_mask"],
                    fuse_vae_embedding_in_latents=True,
                )[:, :, 1:2].float().cpu()
                error = difference(probe["velocity"], reference)
                passed = (error["finite"] and error["relative_l2"] <= VELOCITY_RELATIVE_L2_LIMIT
                          and error["max_abs"] <= VELOCITY_MAX_ABS_LIMIT)
                rows.append({"seed": seed, "velocity_equivalence_error": error,
                             "within_predeclared_tolerance": passed, "trace": probe["trace"]})
                arrays[f"seed{seed}_prediction"] = probe["prediction"].numpy()
                arrays[f"seed{seed}_velocity"] = probe["velocity"].numpy()
                arrays[f"seed{seed}_reference_velocity"] = reference.numpy()
                arrays[f"seed{seed}_input_noise"] = probe["input_noise"].numpy()
    finally:
        for handle in handles:
            handle.remove()
    cache_unchanged = before_hash == tensor_hash(keys)
    condition_unchanged = before_conditioning == tensor_hash(conditioning)
    rng_unchanged = torch.equal(cpu_rng, torch.get_rng_state())
    if cuda_rng:
        rng_unchanged = rng_unchanged and all(
            torch.equal(left, right) for left, right in zip(cuda_rng, torch.cuda.get_rng_state_all()))
    replay = model.infer_action(**kwargs)
    # A same-input replay alone cannot detect graph-buffer overwrites. Deliberately
    # poison the next planning inputs, solely as a storage-lifetime test; no action
    # is executed and this synthetic variation is NOT an additional audit state.
    sentinel_kwargs = dict(kwargs, input_image=-kwargs["input_image"])
    if kwargs.get("proprio") is not None:
        sentinel_kwargs["proprio"] = kwargs["proprio"] + 0.125
    sentinel = model.infer_action(**sentinel_kwargs, return_video_probe_cache=True)
    sentinel_cache = sentinel["video_probe_cache"]
    sentinel_is_different = before_hash != tensor_hash(sentinel_cache["video_k"] + sentinel_cache["video_v"])
    # Includes a different-input compiled planning call: exported buffers must own
    # their storage rather than aliasing replayable graph outputs.
    cache_survives_next_plan = before_hash == tensor_hash(keys)
    condition_survives_next_plan = before_conditioning == tensor_hash(conditioning)
    exported_error = difference(exported["action"], ordinary["action"])
    replay_error = difference(replay["action"], ordinary["action"])
    logged_error = difference(ordinary["action"], logged_action)
    reference_error = None if same_mode_reference is None else difference(ordinary["action"], same_mode_reference)
    count, layers = cache["tokens_per_frame"], model.mot.num_layers
    checks = {
        "all_seed_equivalence_checks": all(r["within_predeclared_tolerance"] for r in rows),
        "only_future_video_queries": calls["probe"]["video_queries"] == [count] * (layers * 4),
        "one_video_head_per_seed": calls["probe"]["video_heads"] == [count] * 4,
        "zero_extra_action_queries": calls["probe"]["action_queries"] == [],
        "zero_text_embedding_recomputations": calls["probe"]["text_embedding"] == [],
        "reference_has_two_slots": calls["reference"]["video_queries"] == [count * 2] * (layers * 4),
        "cache_unchanged": cache_unchanged, "conditioning_unchanged": condition_unchanged,
        "cache_survives_next_plan": cache_survives_next_plan,
        "conditioning_survives_next_plan": condition_survives_next_plan,
        "buffer_lifetime_sentinel_is_different": sentinel_is_different,
        "rng_unchanged": bool(rng_unchanged),
        "export_action_bitwise_unchanged": torch.equal(exported["action"], ordinary["action"]),
        "after_probe_action_bitwise_unchanged": torch.equal(replay["action"], ordinary["action"]),
        "normal_action_nfe_10": all(x["sampling"]["actual_nfe"] == 10 for x in (ordinary, exported, replay, sentinel)),
        "logged_action_reproduced": logged_error["finite"] and logged_error["rmse"] <= LOGGED_ACTION_RMSE_LIMIT,
    }
    # v1 behavior is preserved when no frozen same-mode reference is supplied.
    # v2 does not loosen tolerances: require eager->old eager and compiled->old
    # compiled. Only compiled is expected to reproduce the original compiled log.
    diagnostic_checks = {}
    if same_mode_reference is not None:
        checks["unmodified_same_mode_action_reproduced"] = (
            reference_error["finite"] and reference_error["rmse"] <= LOGGED_ACTION_RMSE_LIMIT)
        if not compiled:
            diagnostic_checks["eager_vs_original_compiled_log"] = checks.pop("logged_action_reproduced")
    return ({"compiled_action_inference": compiled, "checks": checks, "passed": all(checks.values()),
             "diagnostic_checks": diagnostic_checks, "same_mode_reference_error": reference_error,
             "seeds": rows, "measured_calls": calls, "export_action_error": exported_error,
             "after_probe_action_error": replay_error, "logged_action_error": logged_error,
             "buffer_lifetime_test_inputs": "negated image; proprio + 0.125; no environment execution",
             "cache_sha256_before_and_after": before_hash}, arrays)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--stats", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference-actions", type=Path,
                        help="Optional v2: untouched frozen-A actions for both execution modes")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "RUN_RESULT.json").exists():
        raise FileExistsError("Use a unique attempt output; do not overwrite a previous result")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Validation requires exactly one visible CUDA GPU")
    root = Path(__file__).resolve().parents[2]
    metadata = json.loads(args.state.read_text())
    observation_path = args.state.parent / metadata["observation_file"]
    if file_hash(observation_path) != metadata["observation_sha256"]:
        raise ValueError("Staged observation checksum mismatch")
    print("HASHING_MODEL_INPUTS", flush=True)
    if file_hash(args.checkpoint) != CHECKPOINT_SHA256 or file_hash(args.stats) != STATS_SHA256:
        raise ValueError("Released checkpoint or dataset-stat checksum mismatch")
    for relative, expected in PRETRAINED_ASSETS.items():
        print(f"HASHING_PRETRAINED_ASSET {relative}", flush=True)
        if file_hash(args.checkpoint.parent / relative) != expected:
            raise ValueError(f"Pretrained asset checksum mismatch: {relative}")
    import hydra
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from eval_libero_single import (
        DEFAULT_PROMPT, _images_to_model_input, _load_model_checkpoint,
        load_dataset_stats_from_json, set_global_seed,
    )
    with hydra.initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
        cfg = hydra.compose(config_name="sim_libero", overrides=[
            "task=libero_uncond_2cam224_1e-4", f"ckpt={args.checkpoint}",
            f"EVALUATION.dataset_stats_path={args.stats}", f"EVALUATION.output_dir={args.output}",
            "EVALUATION.sigma_shift=5.0", "EVALUATION.num_inference_steps=10",
            "EVALUATION.replan_steps=10", "AUDIT.enabled=false",
        ])
    OmegaConf.save(cfg, args.output / "config.yaml", resolve=True)
    set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    print("LOADING_RELEASED_MODEL", flush=True)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    _load_model_checkpoint(model, str(args.checkpoint))
    model = model.to("cuda").eval()
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(args.stats)))
    with np.load(observation_path, allow_pickle=False) as observation:
        images = {key.removeprefix("image_"): observation[key].copy()
                  for key in observation.files if key.startswith("image_")}
        proprio = torch.from_numpy(observation["normalized_proprio"].copy())
    height, width = map(int, cfg.data.train.video_size)
    image = _images_to_model_input(images, cfg, processor, width, height, "cuda", model.torch_dtype)
    kwargs = dict(prompt=DEFAULT_PROMPT.format(task=metadata["task_description"]),
                  input_image=image, action_horizon=32, proprio=proprio, text_cfg_scale=1.0,
                  num_inference_steps=10, sigma_shift=5.0, rand_device="cpu", tiled=False,
                  initial_noise=torch.tensor(metadata["baseline"]["initial_noise"], dtype=torch.float32))
    logged_action = torch.tensor(metadata["baseline"]["normalized_action"], dtype=torch.float32)
    frozen_reference = None
    if args.reference_actions is not None:
        from reference_future_probe_actions import REFERENCE_SOURCE_SHA256
        frozen_reference = json.loads(args.reference_actions.read_text())
        expected = {"kind": "unmodified_experiment_A_same_mode_actions", "source_sha256": REFERENCE_SOURCE_SHA256,
                    "state_sha256": file_hash(args.state), "checkpoint_sha256": CHECKPOINT_SHA256,
                    "stats_sha256": STATS_SHA256, "actual_nfe": {"0": 10, "1": 10}}
        if any(frozen_reference.get(key) != value for key, value in expected.items()):
            raise ValueError("Frozen same-mode reference provenance mismatch")
        if set(frozen_reference["actions"]) != {"0", "1"}:
            raise ValueError("Both reference execution modes are required")
        for value in frozen_reference["actions"].values():
            if np.asarray(value).shape != (32, 7) or not np.isfinite(value).all():
                raise ValueError("Invalid frozen reference action")
    report = {"kind": "single_state_implementation_validation_not_residual_audit", "state": metadata,
              "started_at": time.time(), "torch": torch.__version__, "cuda": torch.version.cuda,
              "checkpoint_sha256": CHECKPOINT_SHA256, "stats_sha256": STATS_SHA256,
              "pretrained_asset_sha256": PRETRAINED_ASSETS,
              "gpu": torch.cuda.get_device_name(0), "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
              "thresholds": {"velocity_relative_l2": VELOCITY_RELATIVE_L2_LIMIT,
                             "velocity_max_abs": VELOCITY_MAX_ABS_LIMIT,
                             "logged_action_rmse": LOGGED_ACTION_RMSE_LIMIT}, "modes": []}
    if frozen_reference is not None:
        report["reference_actions_sha256"] = file_hash(args.reference_actions)
        report["reference_source_sha256"] = frozen_reference["source_sha256"]
        report["validation_protocol"] = "v2_same_mode_frozen_A_plus_original_compiled_log"
    write_json(args.output / "runtime.json", {k: v for k, v in report.items() if k != "state"})
    for compiled in (False, True):
        print(f"VALIDATING_MODE compiled={compiled}", flush=True)
        reference_action = (None if frozen_reference is None else
                            torch.tensor(frozen_reference["actions"][str(int(compiled))], dtype=torch.float32))
        result, arrays = validate_mode(model, kwargs, logged_action, compiled=compiled,
                                      same_mode_reference=reference_action)
        report["modes"].append(result)
        np.savez_compressed(args.output / f"probe_tensors_compiled_{int(compiled)}.npz", **arrays)
        write_json(args.output / "PARTIAL_RESULT.json", report)
        print(json.dumps({"compiled": compiled, "checks": result["checks"]}), flush=True)
    try:
        require_native_replan_alignment(10)
    except ValueError:
        report["e10_residual_pairing_rejected"] = True
    else:
        report["e10_residual_pairing_rejected"] = False
    report["passed"] = all(mode["passed"] for mode in report["modes"]) and report["e10_residual_pairing_rejected"]
    report["finished_at"] = time.time()
    write_json(args.output / "RUN_RESULT.json", report)
    if not report["passed"]:
        raise RuntimeError("Implementation validation failed; inspect RUN_RESULT.json")
    write_json(args.output / "GPU_SMOKE_COMPLETE.json", {
        "passed": True, "result_sha256": file_hash(args.output / "RUN_RESULT.json"),
        "experiment_B_complete": False, "rollouts_executed": 0,
    })


if __name__ == "__main__":
    main()
