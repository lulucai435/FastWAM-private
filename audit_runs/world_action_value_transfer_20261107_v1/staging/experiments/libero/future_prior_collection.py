"""Lossless E16 or explicitly opted-in C0 E12 observational collection.

Each plan has four one-NFE cached Video probes. VAE ground truth and statistics
are computed offline; E16 saves [0,4,8,12,16], C0 saves only [0,4,8,12]. Incomplete last
chunks are kept explicitly, but cannot become action-tail transition samples.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from experiments.libero.future_prior_probe import (
    PROBE_SEEDS, fixed_probe_noise, probe_native_future_slot, require_native_replan_alignment,
)

FRAME_OFFSETS = (0, 4, 8, 12, 16)
CAMERAS = ("image", "wrist_image")


def future_prior_enabled(cfg) -> bool:
    return bool((cfg.get("FUTURE_PRIOR") or {}).get("enabled", False))


def validate_collection_config(cfg, action_horizon: int) -> None:
    evaluation, train = cfg.EVALUATION, cfg.data.train
    protocol = (cfg.get("FUTURE_PRIOR") or {}).get("protocol", "e16_native_latent")
    if protocol == "e12_partial_rgb":
        if int(evaluation.replan_steps) != 12:
            raise ValueError("C0 partial-RGB protocol requires E=12")
    elif protocol == "e16_native_latent":
        require_native_replan_alignment(int(evaluation.replan_steps))
    else:
        raise ValueError(f"Unknown future-prior protocol: {protocol}")
    steps = evaluation.get("num_inference_steps") or cfg.get("eval_num_inference_steps")
    required = {
        "H32": action_horizon == 32,
        "full_N10": int(steps) == 10,
        "compiled_original_policy": bool(evaluation.get("compile_action_infer", False)),
        "original_shift5": evaluation.get("sigma_shift") == 5.0,
        "unit_text_cfg": float(evaluation.get("text_cfg_scale", 1.0)) == 1.0,
        "cpu_action_noise": str(evaluation.get("rand_device", "cpu")) == "cpu",
        "original_seed42": cfg.get("seed") == 42,
        "original_wait30": evaluation.get("num_steps_wait") == 30,
        "original_gripper": bool(evaluation.get("binarize_gripper", False)),
        "original_action_mode": str(evaluation.get("action_infer_mode", "idm")) == "idm",
        "no_negative_prompt": evaluation.get("negative_prompt", "") == "",
        "no_ensembler": not evaluation.get("use_action_ensembler", False),
        "no_joint_rgb_prediction": not evaluation.get("visualize_future_video", False),
        "not_tiled": not evaluation.get("tiled", False),
        "training_cadence": (int(train.num_frames), int(train.global_sample_stride),
                             int(train.action_video_freq_ratio)) == (33, 1, 4),
        "training_layout": list(train.video_size) == [224, 448]
                           and train.concat_multi_camera == "horizontal",
        "four_fixed_seeds": tuple((cfg.get("FUTURE_PRIOR") or {}).get("probe_seeds", PROBE_SEEDS)) == PROBE_SEEDS,
        "no_other_intervention": not any(bool((cfg.get(key) or {}).get("enabled", False))
                                         for key in ("AUDIT", "ORACLE_DYNAMIC_N", "ADAPTIVE_INTEGRATION")),
    }
    if not all(required.values()):
        raise ValueError(f"Unsupported future-prior protocol: {[k for k, v in required.items() if not v]}")


def as_float_array(value) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().float().cpu().numpy()
    result = np.array(value, dtype=np.float32, copy=True)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite collection tensor")
    return result


def copy_images(images: dict) -> dict[str, np.ndarray]:
    result = {}
    for key in CAMERAS:
        array = np.asarray(images[key])
        if array.shape != (256, 256, 3) or array.dtype != np.uint8:
            raise ValueError(f"Expected lossless uint8 256x256 RGB for {key}")
        result[key] = array.copy()
    return result


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


@torch.no_grad()
def collect_four_probes(model, cache) -> tuple[dict, dict]:
    # Import lazily: the validator itself does not import the collection module.
    from experiments.libero.validate_future_prior_probe import forbid_observation_recompute

    calls = {key: [] for key in ("video_queries", "action_queries", "video_heads", "text_embedding")}
    handles = []

    def hook(key):
        def record(module, args, output):
            calls[key].append(int(args[0].shape[1]))
        return record

    for block in model.video_expert.blocks:
        handles.append(block.self_attn.q.register_forward_hook(hook("video_queries")))
    for block in model.action_expert.blocks:
        handles.append(block.self_attn.q.register_forward_hook(hook("action_queries")))
    handles.append(model.video_expert.head.register_forward_hook(hook("video_heads")))
    handles.append(model.video_expert.text_embedding.register_forward_hook(hook("text_embedding")))
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state_all() if cache["first_frame_latents"].is_cuda else []
    arrays, traces = {}, []
    try:
        with forbid_observation_recompute(model):
            for seed in PROBE_SEEDS:
                probe = probe_native_future_slot(
                    model, cache, fixed_probe_noise(tuple(cache["first_frame_latents"].shape), seed))
                arrays[f"prediction_seed{seed}"] = as_float_array(probe["prediction"])
                arrays[f"velocity_seed{seed}"] = as_float_array(probe["velocity"])
                arrays[f"probe_noise_seed{seed}"] = as_float_array(probe["input_noise"])
                traces.append({"seed": seed, **probe["trace"]})
    finally:
        for handle in handles:
            handle.remove()
    tokens = int(cache["tokens_per_frame"])
    expected = {"video_queries": [tokens] * (4 * model.mot.num_layers),
                "video_heads": [tokens] * 4, "action_queries": [], "text_embedding": []}
    if calls != expected:
        raise ValueError(f"Unexpected measured probe calls: {calls}")
    if not torch.equal(cpu_rng, torch.get_rng_state()) or (cuda_rng and not all(
            torch.equal(a, b) for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all()))):
        raise ValueError("Observational probe changed global RNG")
    return arrays, {"seeds": traces, "measured_calls": calls, "rng_unchanged": True}


class FuturePriorEpisodeRecorder:
    def __init__(self, *, output_root: Path, suite: str, task: int, episode: int,
                 instruction: str, initial_state, seed, source_commit: str, checkpoint: str,
                 execution_steps: int = 16):
        if execution_steps not in (12, 16):
            raise ValueError("Only explicitly defined E12/E16 observational protocols are supported")
        self.execution_steps = execution_steps
        self.frame_offsets = tuple(range(0, execution_steps + 1, 4))
        self.root = output_root / f"future_prior_e{execution_steps}" / suite / f"task{task:02d}" / f"episode{episode:03d}"
        self.root.mkdir(parents=True, exist_ok=False)
        self.payload = {
            "schema": f"future-prior-e{execution_steps}-v1", "complete": False,
            "suite": suite, "task": int(task), "episode": int(episode), "instruction": instruction,
            "initial_state": np.asarray(initial_state).tolist(), "seed": seed,
            "source_commit": source_commit, "checkpoint": checkpoint,
            "H": 32, "E": execution_steps, "K": 4, "full_overlap": 32 - execution_steps, "action_nfe": 10,
            "probe_seeds": list(PROBE_SEEDS), "frame_offsets": list(self.frame_offsets),
            "policy": f"unchanged_full_compiled_N10_except_authorized_E{execution_steps}",
            "ground_truth": ("offline_training_preprocessing_causal_VAE_slot1" if execution_steps == 16
                             else "causal_realized_RGB_offsets_4_8_12_no_complete_future_GT_latent"),
            "plans": [],
        }
        self.current = None
        self._persist()

    def _persist(self):
        write_json(self.root / "episode.json", self.payload)

    def begin_replan(self, *, env_step: int, audit_context: dict, execution_action, model) -> None:
        images = copy_images(audit_context["raw_images"])
        if self.current is not None:
            if (len(self.current["executed"]) != self.execution_steps
                    or env_step - self.current["record"]["env_step"] != self.execution_steps):
                raise ValueError(f"Next replan is not exactly E={self.execution_steps} actions later")
            if any(not np.array_equal(images[key], self.current["images"][-1][key]) for key in CAMERAS):
                raise ValueError("Last realized frame and next planning observation differ")
            self._flush(has_next_replan=True)
        sampling = audit_context["sampling"]
        if (sampling["requested_nfe"], sampling["actual_nfe"], sampling["start_sigma"]) != (10, 10, 1.0):
            raise ValueError("Only full cold-start N10 plans may be recorded")
        arrays = {"normalized_action": as_float_array(audit_context["normalized_action"]),
                  "execution_action": as_float_array(execution_action),
                  "raw_proprio": as_float_array(audit_context["raw_proprio"]),
                  "normalized_proprio": as_float_array(audit_context["normalized_proprio"])}
        for key in ("initial_noise", "initial_flow_state", "timesteps", "deltas"):
            arrays[key] = as_float_array(sampling[key])
        for key in ("normalized_action", "execution_action", "initial_noise", "initial_flow_state"):
            if arrays[key].shape != (32, 7):
                raise ValueError(f"Invalid {key} shape")
        if arrays["timesteps"].shape != (10,) or arrays["deltas"].shape != (10,):
            raise ValueError("Expected ten action integration intervals")
        if not np.array_equal(arrays["initial_noise"], arrays["initial_flow_state"]):
            raise ValueError("Cold flow state must equal its Gaussian noise")
        cache = audit_context["video_probe_cache"]
        arrays["observation_latent"] = as_float_array(cache["first_frame_latents"])
        probe_arrays, measured = collect_four_probes(model, cache)
        arrays.update(probe_arrays)
        record = {"index": len(self.payload["plans"]), "env_step": int(env_step),
                  "action_nfe": int(sampling["actual_nfe"]), "start_sigma": float(sampling["start_sigma"]),
                  "probe": measured}
        self.current = {"record": record, "arrays": arrays, "images": [images], "executed": []}

    def add_executed_action(self, action, raw_images: dict) -> None:
        if self.current is None:
            raise ValueError("No plan to execute")
        index = len(self.current["executed"])
        if index >= self.execution_steps:
            raise ValueError(f"Exceeded E={self.execution_steps}")
        actual = as_float_array(action)
        if not np.array_equal(actual, self.current["arrays"]["execution_action"][index]):
            raise ValueError("Executed action differs from the full-policy prefix")
        self.current["executed"].append(actual)
        if index + 1 in self.frame_offsets:
            self.current["images"].append(copy_images(raw_images))

    def _flush(self, *, has_next_replan: bool) -> None:
        current = self.current
        if current is None:
            return
        arrays = dict(current["arrays"])
        executed = len(current["executed"])
        arrays["executed_actions"] = np.asarray(current["executed"], dtype=np.float32).reshape(-1, 7)
        offsets = [n for n in self.frame_offsets if n <= executed]
        arrays["frame_offsets"] = np.asarray(offsets, dtype=np.int64)
        for key in CAMERAS:
            arrays[f"frames_{key}"] = np.stack([frame[key] for frame in current["images"]])
        if len(current["images"]) != len(offsets):
            raise ValueError("Lossless frame cadence was not captured exactly")
        path = self.root / f"plan{current['record']['index']:04d}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        self.payload["plans"].append({**current["record"], "num_actions_executed": executed,
                                      "has_next_replan": has_next_replan, "file": path.name,
                                      "sha256": file_sha256(path)})
        self.current = None
        self._persist()

    def finalize(self, *, success: bool, termination_reason: str) -> None:
        self._flush(has_next_replan=False)
        self.payload.update(complete=True, success=bool(success), termination_reason=termination_reason,
                            transitions=max(0, len(self.payload["plans"]) - 1))
        self._persist()


def training_video_tensor(frames: dict, processor, cfg) -> torch.Tensor:
    """Training image transforms + RobotVideoDataset layout, without instruction RNG.

    Normal policy preprocessing is intentionally untouched (PIL uint8 resize).
    GT follows training's float ToTensor -> tensor Resize -> concatenation path.
    """
    from fastwam.datasets.dataset_utils import ResizeSmallestSideAspectPreserving, CenterCrop, Normalize

    if tuple(meta["key"] for meta in processor.shape_meta["images"]) != CAMERAS:
        raise ValueError("Unexpected training camera order")
    if int(processor.num_output_cameras) != 2 or cfg.data.train.concat_multi_camera != "horizontal":
        raise ValueError("Expected horizontal two-camera training layout")
    processed = []
    for meta in processor.shape_meta["images"]:
        key = meta["key"]
        raw = np.asarray(frames[key])
        if raw.shape != (5, 256, 256, 3) or raw.dtype != np.uint8:
            raise ValueError("GT requires five lossless RGB frames per camera")
        value = torch.from_numpy(raw.copy()).permute(0, 3, 1, 2)
        transforms = processor.train_transforms
        transforms = transforms[key] if isinstance(transforms, dict) else transforms
        for transform in transforms:
            value = transform(value)
        if tuple(value.shape) != (5, *map(int, meta["shape"])):
            raise ValueError("Training image transforms returned an unexpected shape")
        processed.append(value)
    video = torch.cat(processed, dim=-1)
    height, width = map(int, cfg.data.train.video_size)
    size = {"img_h": height, "img_w": width}
    video = ResizeSmallestSideAspectPreserving(size)(video)
    video = CenterCrop(size)(video)
    video = Normalize({"mean": 0.5, "std": 0.5})(video)
    return video.permute(1, 0, 2, 3).unsqueeze(0).contiguous()


@torch.no_grad()
def encode_realized_future(model, frames: dict, processor, cfg) -> torch.Tensor:
    """Use the actual causal VAE with scale; never encode +16 as an isolated image."""
    video = training_video_tensor(frames, processor, cfg).to(device=model.device, dtype=model.torch_dtype)
    encoded = model.vae.model.encode(video, model.vae.scale)
    if encoded.ndim != 5 or encoded.shape[2] != 2:
        raise ValueError("Five input frames must yield observation + one future VAE slot")
    result = encoded[:, :, 1:2].detach().float().cpu().clone()
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite realized future latent")
    return result
