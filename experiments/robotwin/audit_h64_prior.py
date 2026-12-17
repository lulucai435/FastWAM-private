"""Full-weight H64 KV/tail audit on a real dataset state; not a policy-quality test.

Run separately on an approved GPU after training. Never reuses the old tail in
denoising and never executes simulator actions or allocates cluster resources.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def tensor_digest(tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        value = tensor.detach().cpu().contiguous()
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def audit(model, kwargs, expected_action_dim=14):
    from experiments.robotwin.fastwam_policy.deploy_policy import WorldActionRobotWinPolicy

    if kwargs["action_horizon"] != 64 or kwargs["num_inference_steps"] != 10:
        raise ValueError("The controlled audit requires H64 and N10")
    if kwargs.get("sigma_shift") != 5.0 or model.action_expert.action_dim != expected_action_dim:
        raise ValueError("The audit requires release sigma shift 5 and the expected action dimension")
    if kwargs.get("action_prior") is not None or kwargs.get("start_sigma", 1.0) != 1.0:
        raise ValueError("Prior-guided denoising is outside this audit")
    if kwargs.get("compile_action_infer", False):
        raise ValueError("This trace audit uses eager inference")
    options = dict(kwargs, return_sampling_metadata=True)
    baseline = model.infer_action(**options, return_video_probe_cache=True)
    shape = list(baseline["video_probe_cache"]["first_frame_latents"].shape)
    temporal_factor = int(model.vae.temporal_downsample_factor)
    if temporal_factor != 4:
        raise ValueError("Expected released VAE temporal factor 4")
    shape[2] = 64 // (4 * temporal_factor)
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(913), dtype=torch.float32)
    tokens = int(baseline["video_probe_cache"]["tokens_per_frame"])
    reference_action = baseline["action"].clone()
    reference_nfe = baseline["sampling"]["actual_nfe"]
    del baseline

    calls = {"video_queries": [], "action_queries": [], "vae_encodes": 0}
    handles = []
    def query_hook(kind):
        def record(module, args, output):
            calls[kind].append(int(args[0].shape[1]))
        return record
    for block in model.video_expert.blocks:
        handles.append(block.self_attn.q.register_forward_hook(query_hook("video_queries")))
    for block in model.action_expert.blocks:
        handles.append(block.self_attn.q.register_forward_hook(query_hook("action_queries")))
    original_encode = model._encode_input_image_latents_tensor
    def encode(*args, **kw):
        calls["vae_encodes"] += 1
        return original_encode(*args, **kw)
    model._encode_input_image_latents_tensor = encode
    try:
        exported = model.infer_action(**options, future_video_noise=noise, action_video_freq_ratio=4)
    finally:
        model._encode_input_image_latents_tensor = original_encode
        for handle in handles:
            handle.remove()

    cache = exported["future_video_cache"]
    slots = cache["slots"]
    tensors = [tensor for slot in slots for name in ("video_k", "video_v") for tensor in slot[name]]
    before = tensor_digest(tensors)
    policy = object.__new__(WorldActionRobotWinPolicy)
    policy.last_normalized_action = exported["action"].clone()
    policy.actions_since_plan = 24
    tail = policy.get_previous_action_tail()
    tail_owns_storage = tail.data_ptr() != policy.last_normalized_action[24:].data_ptr()
    delta = exported["action"].float() - reference_action.float()
    finite_error = bool(torch.isfinite(delta).all())
    error = {"rmse": float(delta.square().mean().sqrt()) if finite_error else None,
             "max_abs": float(delta.abs().max()) if finite_error else None,
             "bitwise_equal": torch.equal(exported["action"], reference_action)}
    # Different inputs test buffer lifetime only; no simulator step is executed.
    sentinel_options = dict(options, input_image=-kwargs["input_image"])
    if kwargs.get("proprio") is not None:
        sentinel_options["proprio"] = kwargs["proprio"] + 0.125
    sentinel = model.infer_action(**sentinel_options, future_video_noise=noise,
                                 action_video_freq_ratio=4)
    sentinel_tensors = [tensor for slot in sentinel["future_video_cache"]["slots"]
                        for name in ("video_k", "video_v") for tensor in slot[name]]
    layers = model.mot.num_layers
    checks = {
        "action_shape": tuple(exported["action"].shape) == (64, expected_action_dim),
        "action_finite": bool(torch.isfinite(exported["action"]).all()),
        "nfe_10": reference_nfe == exported["sampling"]["actual_nfe"] == sentinel["sampling"]["actual_nfe"] == 10,
        "one_vae_encode": calls["vae_encodes"] == 1,
        "one_five_slot_video_pass": calls["video_queries"] == [tokens * 5] * layers,
        "no_extra_action_pass": calls["action_queries"] == [64] * (10 * layers),
        "four_future_slots": [slot["native_slot"] for slot in slots] == [1, 2, 3, 4],
        "slot_time_offsets": [slot["new_frame_offsets"] for slot in slots]
            == [list(range(i * 16 + 4, (i + 1) * 16 + 1, 4)) for i in range(4)],
        "kv_layer_and_token_shapes": all(len(slot[name]) == layers and
            all(t.shape[1] == tokens for t in slot[name]) for slot in slots for name in ("video_k", "video_v")),
        "kv_finite": all(bool(torch.isfinite(t).all()) for t in tensors),
        "noisy_sigma_one": cache["sigma"] == 1.0,
        "e24_tail_shape": tuple(tail.shape) == (40, expected_action_dim),
        "e24_tail_exact": torch.equal(tail, exported["action"][24:64]),
        "tail_owns_storage": tail_owns_storage,
        "cache_survives_next_plan": tensor_digest(tensors) == before,
        "sentinel_cache_differs": tensor_digest(sentinel_tensors) != before,
        # Fixed before a full-weight result; report numerical differences, never
        # silently loosen these limits to pass a checkpoint.
        "action_numerical_equivalence": finite_error and error["rmse"] <= 0.001 and error["max_abs"] <= 0.01,
    }
    return {"passed": all(checks.values()), "checks": checks, "calls": calls,
            "action_error": error, "action_error_limits": {"rmse": 0.001, "max_abs": 0.01},
            "horizon": 64, "execution_horizon": 24, "nfe": 10, "sigma_shift": 5.0,
            "action_seed": kwargs.get("seed"), "future_noise_seed": 913,
            "tokens_per_frame": tokens, "layers": layers, "future_kv_sha256": before,
            "future_slots": [{"native_slot": slot["native_slot"], "new_frame_offsets": slot["new_frame_offsets"],
                              "k_shapes": [list(t.shape) for t in slot["video_k"]],
                              "v_shapes": [list(t.shape) for t in slot["video_v"]]} for slot in slots],
            "normalized_action": exported["action"].tolist() if checks["action_finite"] else None,
            "normalized_e24_tail": tail.tolist() if bool(torch.isfinite(tail).all()) else None,
            "policy_quality_verified": False, "prior_reuse_enabled": False,
            "executed_environment_steps": 0,
            "note": "Noisy sigma=1 future KV, not denoised observations. Sentinel is a storage-lifetime test only."}


def file_digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def compose_audit_config(root, dataset, stats, checkpoint, output):
    """Compose a standalone audit without relying on a Hydra-launched job."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from fastwam.utils import misc

    misc.register_work_dir(Path(output).resolve())
    with initialize_config_dir(version_base="1.3", config_dir=str(Path(root).resolve() / "configs")):
        cfg = compose(config_name="sim_robotwin", overrides=["task=robotwin_uncond_3cam_384_h64_1e-4"])
    # compose() does not initialize HydraConfig. Replace the Hydra runtime
    # interpolation before saving a resolved configuration (and before data IO).
    cfg.EVALUATION.output_dir = str(Path(output).resolve())
    cfg.EVALUATION.action_horizon = 64
    cfg.EVALUATION.replan_steps = 24
    cfg.EVALUATION.num_inference_steps = 10
    cfg.EVALUATION.sigma_shift = 5.0
    cfg.EVALUATION.dataset_stats_path = str(Path(stats).resolve())
    cfg.ckpt = str(Path(checkpoint).resolve())
    cfg.data.val.dataset_dirs = [str(Path(dataset).resolve())]
    cfg.data.val.pretrained_norm_stats = str(Path(stats).resolve())
    OmegaConf.update(cfg, "data.val.use_text_embed_cache", False, force_add=True)
    OmegaConf.resolve(cfg)
    return cfg


def main():
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from fastwam.datasets.lerobot import base_lerobot_dataset

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "dataset", "stats", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--index", type=int, default=0, help="State in the held-out split")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new audit output directory")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Run on exactly one visible, explicitly approved GPU")
    root = Path(__file__).resolve().parents[2]
    args.output.mkdir(parents=True)
    cfg = compose_audit_config(root, args.dataset, args.stats, args.checkpoint, args.output)
    OmegaConf.save(cfg, args.output / "config.yaml", resolve=True)
    node = cfg.data.val
    base_lerobot_dataset.MAX_GETITEM_ATTEMPT = 1
    dataset = instantiate(node, use_text_embed_cache=False)
    if not 0 <= args.index < len(dataset):
        raise ValueError("Held-out state index out of range")
    sample = dataset._get(args.index)
    if tuple(sample["video"].shape) != (3, 17, 384, 320) or tuple(sample["action"].shape) != (64, 14):
        raise ValueError("Production loader did not return expected H64 tensors")
    checkpoint_hash, stats_hash = file_digest(args.checkpoint), file_digest(args.stats)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    payload = model.load_checkpoint(args.checkpoint)
    checkpoint_step = int(payload.get("step") or 0)
    if "mot" not in payload or "proprio_encoder" not in payload or checkpoint_step <= 0:
        raise ValueError("Require a trained full MoT/proprio checkpoint with recorded nonzero step")
    del payload
    model = model.to("cuda").eval()
    kwargs = dict(prompt=sample["prompt"], input_image=sample["video"][:, 0],
                  proprio=sample["proprio"][0], action_horizon=64, num_inference_steps=10,
                  sigma_shift=5.0, seed=42, rand_device="cpu", text_cfg_scale=1.0, tiled=False)
    result = audit(model, kwargs)
    result.update(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=checkpoint_hash,
                  checkpoint_step=checkpoint_step,
                  stats_sha256=stats_hash, dataset=str(args.dataset.resolve()),
                  split="val", index=args.index, prompt=sample["prompt"],
                  gpu=torch.cuda.get_device_name(0), torch_version=torch.__version__)
    with (args.output / "result.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": result["passed"], "checks": result["checks"]}), flush=True)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
