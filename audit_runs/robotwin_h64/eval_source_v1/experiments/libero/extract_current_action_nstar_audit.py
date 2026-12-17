"""Extract first-step Action-DiT features for the unchanged Experiment-C states.

This replays ordinary NFE10 inference with the saved sigma=1 Gaussian noise. It
does not create an environment, rerun the NFE oracle, or change the sampled action.
Current Video-DiT features are reused from the completed feature audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from extract_feature_nstar_audit import audited_states, load_labels
from followup_refinement_audit import array_hash, load_episodes, load_runtime, rmse, write_json


ACTION_FEATURE_LAYERS = (0, 7, 14, 22, 29)
ACTION_REPRESENTATION = "post_hidden_mean"
VELOCITY_STAT_NAMES = ("mean", "std", "rms", "max_abs")
EXPECTED_VIDEO_LAYERS = (0, 7, 14, 22, 29)
EXPECTED_VIDEO_REPRESENTATIONS = ("post_hidden_mean", "k_mean", "v_mean")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validated_video_metadata(video_root: Path, state: dict) -> dict:
    path = video_root / "metadata" / f"{state['identity']}.json"
    metadata = json.loads(path.read_text())
    if metadata["state_id"] != state["identity"]:
        raise AssertionError(f"Video state identity mismatch: {path}")
    if tuple(metadata["feature_layers"]) != EXPECTED_VIDEO_LAYERS:
        raise AssertionError(f"Unexpected Video-DiT layers: {path}")
    if tuple(metadata["feature_representations"]) != EXPECTED_VIDEO_REPRESENTATIONS:
        raise AssertionError(f"Unexpected Video-DiT representations: {path}")
    if {float(key): int(value) for key, value in metadata["labels"].items()} != state["labels"]:
        raise AssertionError(f"Video label mismatch: {path}")
    feature_path = Path(metadata["feature_file"])
    if sha256(feature_path) != metadata["feature_sha256"]:
        raise AssertionError(f"Video feature checksum mismatch: {feature_path}")
    with np.load(feature_path, allow_pickle=False) as arrays:
        if arrays["pooled"].shape != (5, 3, 3072) or not np.isfinite(arrays["pooled"]).all():
            raise AssertionError(f"Invalid current Video-DiT feature: {feature_path}")
    return metadata


def extract_one(state: dict, cfg, model, processor, video_root: Path, output: Path) -> dict:
    from eval_libero_single import DEFAULT_PROMPT, _images_to_model_input

    episode, replan = state["episode"], state["replan"]
    video_metadata = validated_video_metadata(video_root, state)
    observation_path = (Path(episode["source_file"]).parent / replan["observation_file"]).resolve()
    with np.load(observation_path, allow_pickle=False) as observation:
        images = {
            key.removeprefix("image_"): observation[key].copy()
            for key in observation.files if key.startswith("image_")
        }
        normalized_proprio = observation["normalized_proprio"].copy().astype(np.float32)
        raw_proprio = observation["raw_proprio"].copy().astype(np.float32)
    height, width = map(int, cfg.data.train.video_size)
    input_image = _images_to_model_input(
        images, cfg, processor, width, height, "cuda", model.torch_dtype
    )
    noise = torch.as_tensor(replan["baseline"]["initial_noise"], dtype=torch.float32)
    inference = model.infer_action(
        prompt=DEFAULT_PROMPT.format(task=episode["task_description"]),
        input_image=input_image,
        action_horizon=episode["action_horizon"],
        proprio=torch.from_numpy(normalized_proprio),
        negative_prompt="",
        text_cfg_scale=1.0,
        num_inference_steps=10,
        sigma_shift=5.0,
        initial_noise=noise,
        seed=None,
        rand_device="cpu",
        tiled=False,
        compile_action_infer=True,
        return_sampling_metadata=True,
        action_feature_layers=ACTION_FEATURE_LAYERS,
    )
    action = inference["action"].detach().cpu().float().numpy()
    action_rmse = rmse(action, replan["baseline"]["normalized_action"])
    if action_rmse > 0.001:
        raise AssertionError(f"Full-NFE replay drift {action_rmse:.8g}: {state['identity']}")

    features = inference["action_first_features"]
    pooled = features["pooled"].detach().cpu().float().numpy()
    velocity_stats = features["velocity_stats"].detach().cpu().float().numpy()
    if pooled.shape != (5, 1024) or not np.isfinite(pooled).all():
        raise AssertionError(f"Unexpected Action-DiT features {pooled.shape}: {state['identity']}")
    if velocity_stats.shape != (4, 7) or not np.isfinite(velocity_stats).all():
        raise AssertionError(f"Unexpected velocity statistics {velocity_stats.shape}: {state['identity']}")
    if tuple(features["layer_indices"]) != ACTION_FEATURE_LAYERS:
        raise AssertionError("Action feature-layer metadata changed.")
    if features["representation"] != ACTION_REPRESENTATION:
        raise AssertionError("Action feature representation changed.")
    if tuple(features["velocity_stat_names"]) != VELOCITY_STAT_NAMES:
        raise AssertionError("Velocity statistic names changed.")
    if features["sigma"] != 1.0 or features["timestep"] != 1000.0:
        raise AssertionError(f"Expected first Action-DiT forward at sigma=1, got {features['sigma']}")

    feature_path = output / "states" / f"{state['identity']}.npz"
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = feature_path.with_name(f".{feature_path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(
        temporary,
        action_pooled=pooled,
        first_velocity_stats=velocity_stats,
        normalized_proprio=normalized_proprio,
        raw_proprio=raw_proprio,
    )
    os.replace(temporary, feature_path)
    sampling = inference["sampling"]
    metadata = dict(
        schema_version=1,
        state_id=state["identity"],
        suite_name=episode["suite_name"], task_id=episode["task_id"],
        episode_id=episode["episode_id"], episode_success=episode["success"],
        control_chunk_index=replan["control_chunk_index"], env_step=replan["env_step"],
        task_description=episode["task_description"],
        labels={format(tolerance, "g"): state["labels"][tolerance] for tolerance in state["labels"]},
        source_episode=episode["source_file"], observation_file=str(observation_path),
        observation_sha256=sha256(observation_path),
        source_video_metadata=str((video_root / "metadata" / f"{state['identity']}.json").resolve()),
        source_video_feature=video_metadata["feature_file"],
        source_video_feature_sha256=video_metadata["feature_sha256"],
        feature_file=str(feature_path.resolve()), feature_sha256=sha256(feature_path),
        input_hashes=dict(
            image=array_hash(input_image), normalized_proprio=array_hash(normalized_proprio),
            noise=array_hash(noise),
        ),
        action_feature_layers=ACTION_FEATURE_LAYERS,
        action_representation=ACTION_REPRESENTATION,
        action_feature_shape=pooled.shape,
        action_token_count=features["token_count"],
        first_action_timestep=features["timestep"], first_action_sigma=features["sigma"],
        velocity_stat_names=VELOCITY_STAT_NAMES, velocity_stats_shape=velocity_stats.shape,
        full_nfe_replay_rmse=action_rmse,
        sampling=dict(
            start_sigma=sampling["start_sigma"], requested_nfe=sampling["requested_nfe"],
            actual_nfe=sampling["actual_nfe"], initial_noise_hash=array_hash(sampling["initial_noise"]),
            timesteps=np.asarray(sampling["timesteps"], dtype=np.float32).tolist(),
            deltas=np.asarray(sampling["deltas"], dtype=np.float32).tolist(),
        ),
        source_commit=os.environ.get("FASTWAM_SOURCE_COMMIT", "unknown"),
    )
    write_json(output / "metadata" / f"{state['identity']}.json", metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--expansion", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--video-features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    labels = load_labels(args.labels)
    states = audited_states(load_episodes([args.pilot, args.expansion]), labels)
    if len(list((args.video_features / "metadata").glob("*.json"))) != 295:
        raise ValueError("Expected exactly 295 reusable current Video-DiT states.")
    cfg, model, processor = load_runtime(args.output / "runtime")
    preflight = [
        next(state for state in states if state["episode"]["suite_name"] == suite)
        for suite in ("libero_10", "libero_spatial")
    ]
    selected = preflight if args.preflight_only else preflight + [state for state in states if state not in preflight]
    completed = []
    with torch.no_grad():
        for index, state in enumerate(selected):
            metadata_path = args.output / "metadata" / f"{state['identity']}.json"
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text())
                feature_path = Path(metadata["feature_file"])
                if sha256(feature_path) != metadata["feature_sha256"]:
                    raise AssertionError(f"Existing feature checksum failed: {feature_path}")
            else:
                metadata = extract_one(state, cfg, model, processor, args.video_features, args.output)
            completed.append(metadata)
            print(
                f"ACTION_FEATURE {index + 1}/{len(selected)} {state['identity']} "
                f"replay_rmse={metadata['full_nfe_replay_rmse']:.8g}", flush=True
            )
            if index + 1 == len(preflight):
                write_json(args.output / "PREFLIGHT_COMPLETE.json", dict(
                    states=[row["state_id"] for row in completed],
                    max_full_nfe_replay_rmse=max(row["full_nfe_replay_rmse"] for row in completed),
                    action_feature_shape=completed[0]["action_feature_shape"],
                    action_feature_layers=ACTION_FEATURE_LAYERS,
                    first_action_sigma=1.0,
                    policy_gate="feature-returning NFE10 actions match saved normal NFE10 actions",
                ))
    marker = "PREFLIGHT_COMPLETE.json" if args.preflight_only else "RAW_COMPLETE.json"
    write_json(args.output / marker, dict(
        states=len(completed), expected_states=len(selected),
        action_feature_layers=ACTION_FEATURE_LAYERS,
        action_representation=ACTION_REPRESENTATION,
        first_action_sigma=1.0,
        max_full_nfe_replay_rmse=max(row["full_nfe_replay_rmse"] for row in completed),
        policy_behavior="ordinary NFE10 replay; no environment; no adaptive sampling",
        completed_at=time.time(),
    ))


if __name__ == "__main__":
    main()
