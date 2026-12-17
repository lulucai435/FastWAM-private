"""Read-only source-data audit for the previous-action future-residual experiment.

This does not run a model or manufacture residuals. It checks every saved replan,
recomputes Experiment-A labels, and exports an input inventory for offline replay.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml


def native_slots(num_frames: int, video_stride: int, temporal_factor: int) -> list[dict]:
    if min(num_frames, video_stride, temporal_factor) < 1:
        raise ValueError("Frame count, stride, and temporal factor must be positive")
    if (num_frames - 1) % (video_stride * temporal_factor):
        raise ValueError("Training window does not contain complete VAE groups")
    offsets = list(range(0, num_frames, video_stride))
    slots = [{"slot": 0, "new_frame_offsets": [0], "endpoint": 0}]
    for start in range(1, len(offsets), temporal_factor):
        group = offsets[start : start + temporal_factor]
        slots.append({"slot": len(slots), "new_frame_offsets": group, "endpoint": group[-1]})
    return slots


def tail_errors(previous: np.ndarray, current: np.ndarray, executed: int) -> tuple[float, float]:
    previous = np.asarray(previous, dtype=np.float32)
    current = np.asarray(current, dtype=np.float32)
    if previous.shape != (32, 7) or current.shape != (32, 7):
        raise ValueError("Expected the original H=32, D=7 action protocol")
    if not 0 < executed <= 28:
        raise ValueError("Need at least four aligned actions after a nonempty execution")
    if not np.isfinite(previous).all() or not np.isfinite(current).all():
        raise ValueError("Nonfinite action")
    difference = previous[executed:] - current[: 32 - executed]
    return (float(np.sqrt(np.mean(difference[:4] ** 2))),
            float(np.sqrt(np.mean(difference ** 2))))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_observation(path: Path) -> dict:
    expected = {
        "image_image": ((256, 256, 3), np.dtype("uint8")),
        "image_wrist_image": ((256, 256, 3), np.dtype("uint8")),
        "raw_proprio": ((8,), np.dtype("float32")),
        "normalized_proprio": ((1, 8), np.dtype("float32")),
    }
    with np.load(path, allow_pickle=False) as arrays:
        for key, (shape, dtype) in expected.items():
            value = arrays[key]
            if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
                raise ValueError(f"Invalid observation field {path}:{key}")
        return {key: {"shape": list(arrays[key].shape), "dtype": str(arrays[key].dtype)}
                for key in arrays.files}


def audit(roots: list[Path], reference_csv: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing audit: {output}")
    with reference_csv.open(newline="") as stream:
        reference_rows = list(csv.DictReader(stream))
    reference = {(r["episode"], int(r["control_chunk_index"])): r for r in reference_rows}
    if len(reference) != len(reference_rows):
        raise ValueError("Duplicate reference transitions")
    files = {str(reference_csv.resolve()): sha256(reference_csv)}
    rows, episodes, seen, layouts, configs = [], [], set(), [], []
    action_nfe, execution_lengths = Counter(), Counter()
    baseline_execution_mismatches = 0
    max_label_difference = 0.0
    for root in roots:
        config_paths = [p for p in (root / "manager_config.yaml", root / "followup_config.yaml") if p.is_file()]
        if len(config_paths) != 1:
            raise ValueError(f"Expected one recorded config under {root}")
        cfg_path = config_paths[0]
        cfg = yaml.safe_load(cfg_path.read_text())
        train = cfg["data"]["train"]
        config = {"path": str(cfg_path), "num_frames": train["num_frames"],
                  "action_video_freq_ratio": train["action_video_freq_ratio"],
                  "global_sample_stride": train["global_sample_stride"],
                  "video_size": train["video_size"], "concat_multi_camera": train["concat_multi_camera"],
                  "configured_replan_steps": cfg["EVALUATION"]["replan_steps"]}
        configs.append(config)
        if (config["num_frames"], config["action_video_freq_ratio"], config["global_sample_stride"],
                config["configured_replan_steps"]) != (33, 4, 1, 10):
            raise ValueError(f"Unexpected original protocol: {config}")
        files[str(cfg_path.resolve())] = sha256(cfg_path)
        paths = sorted((root / "adaptive_refinement_audit" / "episodes").glob("*.json"))
        if not paths:
            raise ValueError(f"No episode records in {root}")
        for path in paths:
            episode = json.loads(path.read_text())
            label = f"{episode['suite_name']}/task{episode['task_id']}/ep{episode['episode_id']}"
            if label in seen:
                raise ValueError(f"Duplicate episode {label}")
            seen.add(label)
            files[str(path.resolve())] = sha256(path)
            if not episode["task_description"] or not episode["initial_state"]:
                raise ValueError(f"Missing replay metadata: {path}")
            if (episode["action_horizon"], episode["action_dim"], episode["configured_replan_steps"]) != (32, 7, 10):
                raise ValueError(f"Unexpected episode protocol: {path}")
            replans = episode["replans"]
            observations = []
            for idx, replan in enumerate(replans):
                if replan["control_chunk_index"] != idx:
                    raise ValueError(f"Nonconsecutive replan indices: {path}")
                observation = (path.parent / replan["observation_file"]).resolve()
                layouts.append(check_observation(observation))
                files[str(observation)] = sha256(observation)
                observations.append(str(observation))
                baseline = replan["baseline"]
                action_nfe[int(baseline["actual_nfe"])] += 1
                for key in ("normalized_action", "execution_action", "initial_noise", "initial_flow_state"):
                    array = np.asarray(baseline[key])
                    if array.shape != (32, 7) or not np.isfinite(array).all():
                        raise ValueError(f"Invalid {key}: {path}:{idx}")
                if baseline["start_sigma"] != 1 or baseline["requested_nfe"] != 10 or baseline["actual_nfe"] != 10:
                    raise ValueError(f"Not Full Fast-WAM: {path}:{idx}")
                executed = replan["num_actions_executed"]
                if not 0 < executed <= 10:
                    raise ValueError(f"Invalid execution length: {path}:{idx}")
                actual = np.asarray(replan["executed_actions"], dtype=np.float32)
                planned = np.asarray(baseline["execution_action"], dtype=np.float32)[:executed]
                if actual.shape != planned.shape or not np.array_equal(actual, planned):
                    baseline_execution_mismatches += 1
            for idx in range(1, len(replans)):
                previous, current = replans[idx - 1], replans[idx]
                executed = int(previous["num_actions_executed"])
                execution_lengths[executed] += 1
                if executed != 10 or current["env_step"] - previous["env_step"] != executed:
                    raise ValueError(f"Broken transition alignment: {path}:{idx}")
                k4, full = tail_errors(previous["baseline"]["normalized_action"],
                                       current["baseline"]["normalized_action"], executed)
                expected = reference.pop((label, idx))
                difference = max(abs(k4 - float(expected["prefix_4_rmse"])),
                                 abs(full - float(expected["tail_rmse"])))
                max_label_difference = max(max_label_difference, difference)
                if difference > 1e-7:
                    raise ValueError(f"Experiment-A label mismatch: {label}:{idx}: {difference}")
                rows.append({"suite": episode["suite_name"], "task": episode["task_id"],
                             "episode": episode["episode_id"], "transition_idx": idx,
                             "instruction": episode["task_description"], "episode_success": episode["success"],
                             "previous_env_step": previous["env_step"], "current_env_step": current["env_step"],
                             "executed_previous": executed, "overlap": 32 - executed,
                             "action_tail_rmse_K4": k4, "action_tail_rmse_full_overlap": full,
                             "reliable_lt_0p1": int(k4 < 0.1), "episode_file": str(path.resolve()),
                             "previous_observation": observations[idx - 1], "current_observation": observations[idx]})
            videos = list((root / episode["suite_name"] / "videos").glob(
                f"*--episode=task{episode['task_id']}_trial{episode['episode_id']}--*.mp4"))
            episodes.append({"episode": label, "success": episode["success"], "replans": len(replans),
                             "transitions": len(replans) - 1, "video_files": [str(p) for p in videos]})
    if reference:
        raise ValueError(f"{len(reference)} reference transitions not covered")
    if baseline_execution_mismatches:
        raise ValueError(f"{baseline_execution_mismatches} executed chunks differ from baseline")
    if not rows:
        raise ValueError("No transitions")
    errors = np.asarray([r["action_tail_rmse_K4"] for r in rows])
    slots = native_slots(33, 4, 4)  # WanVideoVAE38.temporal_downsample_factor, code-audited.
    summary = {
        "status": "protocol_decision_required_not_experiment_B_complete",
        "episodes": len(episodes), "successful_episodes": sum(e["success"] for e in episodes),
        "tasks": len({(r["suite"], r["task"]) for r in rows}), "suites": sorted({r["suite"] for r in rows}),
        "replans": sum(e["replans"] for e in episodes), "transitions": len(rows),
        "action_nfe_counts": dict(action_nfe), "transition_execution_counts": dict(execution_lengths),
        "all_executed_chunks_equal_logged_full_baseline": baseline_execution_mismatches == 0,
        "reference_max_absolute_label_difference": max_label_difference,
        "K4_mean": float(errors.mean()), "K4_median": float(np.median(errors)),
        "K4_fraction_lt_0p1": float(np.mean(errors < 0.1)), "observation_layout": layouts[0],
        "all_observation_layouts_identical": all(x == layouts[0] for x in layouts),
        "replan_endpoint_inputs_complete": True,
        "native_future_slots": slots, "E": 10, "native_future_slot_at_E": None,
        "lossless_training_cadence_intermediate_frames_recorded": False,
        "mp4_limitation": "libero_utils.save_rollout_video draws camera labels before lossy video encoding",
        "exact_future_GT_reconstructible_from_saved_endpoint_npz": False,
        "probe_model_calls_performed": 0, "full_experiment_B_runnable_as_specified": False,
        "configs": configs, "episode_inventory": episodes,
        "per_task_transitions": dict(sorted(Counter(f"{r['suite']}/task{r['task']}" for r in rows).items())),
    }
    output.mkdir(parents=True)
    with (output / "transition_inputs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "input_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "input_sha256.json").write_text(json.dumps(files, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--expansion", type=Path, required=True)
    parser.add_argument("--reference-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit([args.pilot, args.expansion], args.reference_csv, args.output)
    print(json.dumps({k: v for k, v in result.items() if k not in ("episode_inventory", "configs")}, indent=2))


if __name__ == "__main__":
    main()
