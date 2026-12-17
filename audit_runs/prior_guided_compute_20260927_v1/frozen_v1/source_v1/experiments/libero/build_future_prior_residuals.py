"""Verify complete E16 episodes and encode native future GT using only the VAE."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.libero.audit_future_prior_inputs import tail_errors
from experiments.libero.future_prior_collection import (
    CAMERAS, FRAME_OFFSETS, encode_realized_future, file_sha256, validate_collection_config, write_json,
)
from experiments.libero.future_prior_probe import PROBE_SEEDS, fixed_probe_noise
from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

LATENT_SHAPE = (1, 48, 1, 14, 28)
VAE_SHA256 = "0e913a2ca571c75fcb63385a8edadcca73454af5842596cb1ad11e4142590996"


def expected_action_inputs():
    noise = torch.randn((1, 32, 7), generator=torch.Generator(device="cpu").manual_seed(42),
                        dtype=torch.float32)[0].numpy()
    scheduler = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=5.0)
    times, deltas = scheduler.build_inference_schedule(10, device=torch.device("cpu"), dtype=torch.bfloat16)
    return noise, times.float().numpy(), deltas.float().numpy()


def residual_metrics(predicted, realized, eps=1e-8) -> dict:
    predicted, realized = np.asarray(predicted, dtype=np.float64), np.asarray(realized, dtype=np.float64)
    if predicted.shape != realized.shape or not predicted.size:
        raise ValueError("Latent shapes differ or are empty")
    if not np.isfinite(predicted).all() or not np.isfinite(realized).all():
        raise ValueError("Nonfinite latent")
    p, z = predicted.ravel(), realized.ravel()
    norm = np.linalg.norm(p - z)
    return {"R_l2": float(norm / np.sqrt(z.size)),
            "R_cos": float(1 - np.dot(p, z) / max(np.linalg.norm(p) * np.linalg.norm(z), eps)),
            "R_rel": float(norm / (np.linalg.norm(z) + eps))}


def read_verified_plan(root: Path, record: dict, *, execution_steps: int = 16) -> dict:
    if execution_steps not in (12, 16):
        raise ValueError("Unsupported execution interval")
    path = root / record["file"]
    if path.parent.resolve() != root.resolve() or file_sha256(path) != record["sha256"]:
        raise ValueError("Plan path/hash mismatch")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    for key, value in arrays.items():
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite plan tensor: {path}:{key}")
    for key in ("normalized_action", "execution_action", "initial_noise", "initial_flow_state"):
        if arrays[key].shape != (32, 7) or arrays[key].dtype != np.float32:
            raise ValueError(f"Invalid action shape/dtype: {key}")
    if not np.array_equal(arrays["initial_flow_state"], arrays["initial_noise"]):
        raise ValueError("Initial flow state is not pure noise")
    noise, timesteps, deltas = expected_action_inputs()
    for key, expected in (("initial_noise", noise), ("timesteps", timesteps), ("deltas", deltas)):
        if key not in arrays or not np.array_equal(arrays[key], expected):
            raise ValueError(f"Wrong seed42/shift5 proper-N10 input: {key}")
    if arrays["raw_proprio"].shape != (8,) or arrays["normalized_proprio"].shape != (1, 8):
        raise ValueError("Missing or malformed planning proprioception")
    if arrays["observation_latent"].shape != LATENT_SHAPE:
        raise ValueError("Unexpected observation latent grid")
    executed = record["num_actions_executed"]
    if not 0 < executed <= execution_steps or not np.array_equal(arrays["executed_actions"], arrays["execution_action"][:executed]):
        raise ValueError("Executed prefix was changed or has invalid length")
    offsets = [n for n in range(0, execution_steps + 1, 4) if n <= executed]
    if arrays["frame_offsets"].tolist() != offsets:
        raise ValueError("Wrong realized frame cadence")
    for camera in CAMERAS:
        value = arrays[f"frames_{camera}"]
        if value.shape != (len(offsets), 256, 256, 3) or value.dtype != np.uint8:
            raise ValueError("Missing lossless dual-camera frames")
    for seed in PROBE_SEEDS:
        for kind in ("prediction", "velocity", "probe_noise"):
            if arrays[f"{kind}_seed{seed}"].shape != LATENT_SHAPE:
                raise ValueError("Wrong future latent grid")
        expected = fixed_probe_noise(LATENT_SHAPE, seed).to(torch.bfloat16).float().numpy()
        if not np.array_equal(arrays[f"probe_noise_seed{seed}"], expected):
            raise ValueError("Noise differs from the fixed cross-state seed")
        if not np.array_equal(arrays[f"prediction_seed{seed}"],
                              arrays[f"probe_noise_seed{seed}"] - arrays[f"velocity_seed{seed}"]):
            raise ValueError("Wrong flow sign or reconstruction")
    calls = record["probe"]["measured_calls"]
    if calls != {"video_queries": [98] * 120, "video_heads": [98] * 4,
                 "action_queries": [], "text_embedding": []} or not record["probe"]["rng_unchanged"]:
        raise ValueError("Probe runtime call invariant failed")
    traces = record["probe"]["seeds"]
    expected_layers = [{"layer": layer, "query_tokens": 98, "key_tokens": 196} for layer in range(30)]
    if len(traces) != 4:
        raise ValueError("Missing probe traces")
    for seed, trace in enumerate(traces):
        expected_trace = {"seed": seed, "sigma": 1.0, "timestep": 1000.0, "native_slot": 1,
                          "video_nfe": 1, "action_nfe": 0, "observation_prefills": 0,
                          "layer_shapes": expected_layers}
        if trace != expected_trace:
            raise ValueError("Probe trace does not describe one sigma=1 native future forward")
    return arrays


def collect_residuals(collection: Path, output: Path, *, model, processor, cfg,
                      expected_episodes: set[tuple[str, int, int]]) -> dict:
    validate_collection_config(cfg, 32)
    if int(cfg.EVALUATION.replan_steps) != 16:
        raise ValueError("Native full-future latent analysis is E16 only; C0 uses a separate RGB path")
    files = sorted((collection / "future_prior_e16").glob("*/task*/episode*/episode.json"))
    if not files:
        raise ValueError("No E16 episode artifacts")
    episodes, seen = [], set()
    for path in files:
        record = json.loads(path.read_text())
        identity = (record["suite"], record["task"], record["episode"])
        if identity in seen:
            raise ValueError("Duplicate episode")
        seen.add(identity)
        if not record["complete"] or record["schema"] != "future-prior-e16-v1":
            raise ValueError(f"Incomplete or wrong-schema episode: {path}")
        if (record["H"], record["E"], record["K"], record["full_overlap"], record["action_nfe"]) != (32, 16, 4, 16, 10):
            raise ValueError("Episode protocol differs from E16")
        if record["probe_seeds"] != list(PROBE_SEEDS) or record["frame_offsets"] != list(FRAME_OFFSETS):
            raise ValueError("Episode seeds/cadence changed")
        if record["seed"] != 42 or not record["instruction"] or not record["initial_state"]:
            raise ValueError("Missing original episode conditioning/seed")
        if not record["plans"] or record["transitions"] != len(record["plans"]) - 1:
            raise ValueError("Wrong transition count")
        episodes.append((path, record))
    if seen != expected_episodes:
        raise ValueError(f"Episode coverage mismatch; missing={expected_episodes-seen}, extra={seen-expected_episodes}")
    output.mkdir(parents=True, exist_ok=False)
    (output / "latents").mkdir()
    rows, manifest, transition_files = [], {}, []
    for path, episode in episodes:
        manifest[str(path.resolve())] = file_sha256(path)
        previous = previous_record = None
        for index, plan in enumerate(episode["plans"]):
            if (plan["index"] != index or plan["has_next_replan"] != (index < len(episode["plans"]) - 1)
                    or plan["action_nfe"] != 10 or plan["start_sigma"] != 1.0):
                raise ValueError("Plan sequence/protocol is invalid")
            current = read_verified_plan(path.parent, plan)
            manifest[str((path.parent / plan["file"]).resolve())] = plan["sha256"]
            if previous is not None:
                if previous_record["num_actions_executed"] != 16 or plan["env_step"] - previous_record["env_step"] != 16:
                    raise ValueError("Not a consecutive E16 transition")
                if any(not np.array_equal(previous[f"frames_{cam}"][-1], current[f"frames_{cam}"][0])
                       for cam in CAMERAS):
                    raise ValueError("Next state is not the realized endpoint")
                frames = {cam: previous[f"frames_{cam}"] for cam in CAMERAS}
                gt = encode_realized_future(model, frames, processor, cfg).numpy()
                if gt.shape != LATENT_SHAPE:
                    raise ValueError("Unexpected GT latent shape")
                k4, full = tail_errors(previous["normalized_action"], current["normalized_action"], 16)
                drift = residual_metrics(previous["observation_latent"], current["observation_latent"])
                base = {key: episode[key] for key in ("suite", "task", "episode")}
                base.update(transition_idx=index, previous_env_step=previous_record["env_step"],
                            current_env_step=plan["env_step"], episode_success=episode["success"],
                            action_tail_rmse_K4=k4, action_tail_rmse_full_overlap=full,
                            reliable_lt_0p1=int(k4 < 0.1), **{key.replace("R_", "drift_"): v for key, v in drift.items()})
                predictions = np.stack([previous[f"prediction_seed{seed}"] for seed in PROBE_SEEDS])
                for seed in PROBE_SEEDS:
                    rows.append({**base, "probe_seed": seed, **residual_metrics(predictions[seed], gt)})
                latent_path = output / "latents" / f"transition{len(transition_files):05d}.npz"
                with latent_path.open("xb") as stream:
                    np.savez_compressed(stream, predictions=predictions, realized=gt)
                transition_files.append({**base, "file": str(latent_path.relative_to(output)),
                                         "sha256": file_sha256(latent_path)})
            previous, previous_record = current, plan
    if not rows:
        raise ValueError("No real consecutive transitions; do not report a completed residual audit")
    with (output / "transitions_by_seed.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"schema": "future-prior-residuals-e16-v1", "episodes": len(episodes),
               "transitions": len(transition_files), "rows": len(rows), "M": 4, "E": 16,
               "plans": sum(len(episode["plans"]) for _, episode in episodes),
               "collected_video_probe_nfe": 4 * sum(len(episode["plans"]) for _, episode in episodes),
               "censored_terminal_plans": len(episodes),
               "vae_clip_encodes": len(transition_files), "extra_video_dit_calls_in_postprocessing": 0,
               "drift_convention": "cached runtime observation slot0 at both replans; same original inference preprocessing",
               "gt_convention": "training float ToTensor/Resize, horizontal cameras, [-1,1], causal 5-frame VAE encode slot1",
               "sources": manifest, "transition_files": transition_files,
               "table_sha256": file_sha256(output / "transitions_by_seed.csv")}
    write_json(output / "RESIDUALS_COMPLETE.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--episodes-per-task", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes_per_task < 1:
        parser.error("At least one fixed initial state per task is required")
    if not torch.cuda.is_available():
        raise RuntimeError("Realized GT encoding requires the authorized GPU worker")
    if file_sha256(args.vae) != VAE_SHA256:
        raise ValueError("VAE asset hash mismatch")
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from fastwam.models.wan22.helpers.loader import _load_registered_model
    cfg = OmegaConf.load(args.config)
    processor = instantiate(cfg.data.train.processor).eval()
    vae = _load_registered_model(str(args.vae), "wan_video_vae", torch_dtype=torch.bfloat16, device="cuda").eval()
    model = SimpleNamespace(vae=vae, device="cuda", torch_dtype=torch.bfloat16)
    tasks = [line.strip().split(",") for line in args.tasks.read_text().splitlines() if line.strip()]
    if len({(suite, int(task)) for suite, task in tasks}) != len(tasks):
        raise ValueError("Duplicate task in requested coverage")
    expected = {(suite, int(task), ep) for suite, task in tasks for ep in range(args.episodes_per_task)}
    summary = collect_residuals(args.collection, args.output, model=model, processor=processor, cfg=cfg,
                                expected_episodes=expected)
    summary.update(vae_sha256=file_sha256(args.vae), config_sha256=file_sha256(args.config),
                   requested_tasks_sha256=file_sha256(args.tasks), episodes_per_task=args.episodes_per_task)
    write_json(args.output / "RESIDUALS_COMPLETE.json", summary)
    print(json.dumps({key: summary[key] for key in ("episodes", "transitions", "rows")}), flush=True)


if __name__ == "__main__":
    main()
