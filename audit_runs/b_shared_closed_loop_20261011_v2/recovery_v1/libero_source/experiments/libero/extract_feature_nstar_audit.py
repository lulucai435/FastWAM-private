"""Extract compact Video-DiT features for existing Experiment-C states.

This is replay-only: it reads saved observations and unchanged oracle labels,
runs the ordinary full-NFE action path, and never creates a LIBERO environment.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from followup_refinement_audit import array_hash, load_episodes, load_runtime, rmse, write_json


FEATURE_LAYERS = (0, 7, 14, 22, 29)
REPRESENTATIONS = ("post_hidden_mean", "k_mean", "v_mean")
LABEL_TOLERANCES = (0.005, 0.01, 0.02)


def state_id(episode: dict, replan: dict) -> str:
    return (
        f"{episode['suite_name']}_task{episode['task_id']:02d}"
        f"_episode{episode['episode_id']:03d}_chunk{replan['control_chunk_index']:04d}"
    )


def load_labels(path: Path) -> dict[str, dict[float, int]]:
    result: dict[str, dict[float, int]] = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            tolerance = float(row["tolerance"])
            if tolerance not in LABEL_TOLERANCES:
                continue
            identity = (
                f"{row['suite_name']}_task{int(row['task_id']):02d}"
                f"_episode{int(row['episode_id']):03d}_chunk{int(row['control_chunk_index']):04d}"
            )
            result.setdefault(identity, {})[tolerance] = int(row["required_nfe"])
    if any(set(labels) != set(LABEL_TOLERANCES) for labels in result.values()):
        raise ValueError("Every Experiment-C state must have all requested sensitivity labels.")
    return result


def audited_states(episodes: list[dict], labels: dict[str, dict[float, int]]) -> list[dict]:
    result = []
    for episode in episodes:
        for replan in episode["replans"]:
            if replan.get("oracle") is None:
                continue
            identity = state_id(episode, replan)
            if identity not in labels:
                raise KeyError(f"Missing unchanged Experiment-C label for {identity}")
            result.append(dict(identity=identity, episode=episode, replan=replan, labels=labels[identity]))
    if {state["identity"] for state in result} != set(labels):
        raise ValueError("Feature states and existing Experiment-C labels differ.")
    return sorted(result, key=lambda state: state["identity"])


def extract_one(state: dict, cfg, model, processor, output: Path) -> dict:
    from eval_libero_single import DEFAULT_PROMPT, _images_to_model_input

    episode, replan = state["episode"], state["replan"]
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
        video_feature_layers=FEATURE_LAYERS,
    )
    action = inference["action"].detach().cpu().float().numpy()
    action_rmse = rmse(action, replan["baseline"]["normalized_action"])
    if action_rmse > 0.001:
        raise AssertionError(f"Full-NFE replay drift {action_rmse:.8g}: {state['identity']}")
    features = inference["video_features"]
    pooled = features["pooled"].detach().cpu().float().numpy()
    expected_shape = (len(FEATURE_LAYERS), len(REPRESENTATIONS), 3072)
    if pooled.shape != expected_shape or not np.isfinite(pooled).all():
        raise AssertionError(f"Unexpected pooled features {pooled.shape} for {state['identity']}")
    if tuple(features["layer_indices"]) != FEATURE_LAYERS:
        raise AssertionError("Feature-layer metadata changed.")
    if tuple(features["representations"]) != REPRESENTATIONS:
        raise AssertionError("Feature representation metadata changed.")

    feature_path = output / "states" / f"{state['identity']}.npz"
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = feature_path.with_name(f".{feature_path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(
        temporary,
        pooled=pooled,
        normalized_proprio=normalized_proprio,
        raw_proprio=raw_proprio,
    )
    os.replace(temporary, feature_path)
    sampling = inference["sampling"]
    metadata = dict(
        schema_version=1,
        state_id=state["identity"],
        suite_name=episode["suite_name"],
        task_id=episode["task_id"],
        episode_id=episode["episode_id"],
        episode_success=episode["success"],
        control_chunk_index=replan["control_chunk_index"],
        env_step=replan["env_step"],
        task_description=episode["task_description"],
        labels={format(tolerance, "g"): state["labels"][tolerance] for tolerance in LABEL_TOLERANCES},
        source_episode=episode["source_file"],
        observation_file=str(observation_path),
        observation_sha256=hashlib.sha256(observation_path.read_bytes()).hexdigest(),
        feature_file=str(feature_path.resolve()),
        feature_sha256=hashlib.sha256(feature_path.read_bytes()).hexdigest(),
        input_hashes=dict(
            image=array_hash(input_image),
            normalized_proprio=array_hash(normalized_proprio),
            noise=array_hash(noise),
        ),
        feature_layers=FEATURE_LAYERS,
        feature_representations=REPRESENTATIONS,
        feature_shape=pooled.shape,
        video_token_count=features["token_count"],
        full_nfe_replay_rmse=action_rmse,
        sampling=dict(
            start_sigma=sampling["start_sigma"],
            requested_nfe=sampling["requested_nfe"],
            actual_nfe=sampling["actual_nfe"],
            initial_noise_hash=array_hash(sampling["initial_noise"]),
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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    labels = load_labels(args.labels)
    states = audited_states(load_episodes([args.pilot, args.expansion]), labels)
    cfg, model, processor = load_runtime(args.output / "runtime")
    preflight = [
        next(state for state in states if state["episode"]["suite_name"] == suite)
        for suite in ("libero_10", "libero_spatial")
    ]
    selected = preflight if args.preflight_only else preflight + [
        state for state in states if state not in preflight
    ]
    completed = []
    with torch.no_grad():
        for index, state in enumerate(selected):
            metadata_path = args.output / "metadata" / f"{state['identity']}.json"
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text())
                feature_path = Path(metadata["feature_file"])
                if hashlib.sha256(feature_path.read_bytes()).hexdigest() != metadata["feature_sha256"]:
                    raise AssertionError(f"Existing feature checksum failed: {feature_path}")
            else:
                metadata = extract_one(state, cfg, model, processor, args.output)
            completed.append(metadata)
            print(
                f"FEATURE {index + 1}/{len(selected)} {state['identity']} "
                f"replay_rmse={metadata['full_nfe_replay_rmse']:.8g}", flush=True
            )
            if index + 1 == len(preflight):
                write_json(args.output / "PREFLIGHT_COMPLETE.json", dict(
                    states=[row["state_id"] for row in completed],
                    max_full_nfe_replay_rmse=max(row["full_nfe_replay_rmse"] for row in completed),
                    feature_shape=completed[0]["feature_shape"],
                    feature_layers=FEATURE_LAYERS,
                    policy_gate="feature-returning full-NFE actions match saved normal full-NFE actions",
                ))
    marker = "PREFLIGHT_COMPLETE.json" if args.preflight_only else "RAW_COMPLETE.json"
    write_json(args.output / marker, dict(
        states=len(completed), expected_states=len(selected),
        feature_layers=FEATURE_LAYERS, representations=REPRESENTATIONS,
        labels_tolerances=LABEL_TOLERANCES,
        max_full_nfe_replay_rmse=max(row["full_nfe_replay_rmse"] for row in completed),
        policy_behavior="ordinary full-NFE replay only; no environment; no adaptive NFE",
        completed_at=time.time(),
    ))


if __name__ == "__main__":
    main()
