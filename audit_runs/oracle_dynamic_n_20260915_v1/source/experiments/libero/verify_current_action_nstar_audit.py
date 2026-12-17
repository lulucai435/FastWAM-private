"""Independent integrity, task-split, and metric verification for the audit."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from analyze_current_action_nstar_audit import coarse_class, feature_catalog, macro_f1, rounded_n
from extract_current_action_nstar_audit import (
    ACTION_FEATURE_LAYERS,
    ACTION_REPRESENTATION,
    VELOCITY_STAT_NAMES,
)
from extract_feature_nstar_audit import load_labels
from fastwam.models.wan22.fastwam import FastWAM


PRIMARY_TOLERANCE = 0.01


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def metric_values(target, continuous):
    target = np.asarray(target, dtype=int)
    continuous = np.asarray(continuous, dtype=float)
    prediction = rounded_n(continuous)
    target_coarse, prediction_coarse = coarse_class(target), coarse_class(prediction)
    return dict(
        exact_accuracy=float(np.mean(prediction == target)),
        mean_absolute_n_error=float(np.mean(np.abs(prediction - target))),
        under_prediction_rate=float(np.mean(prediction < target)),
        over_prediction_rate=float(np.mean(prediction > target)),
        coarse_accuracy=float(np.mean(prediction_coarse == target_coarse)),
        coarse_macro_f1=macro_f1(target_coarse, prediction_coarse),
    )


def artifact_manifest(action_root: Path, analysis: Path):
    records = []
    for scope, root in (("action_features", action_root), ("analysis", analysis)):
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            if path == analysis / "artifact_manifest.json":
                continue
            records.append(dict(
                scope=scope, path=str(path.relative_to(root)),
                size_bytes=path.stat().st_size, sha256=sha256(path),
            ))
    payload = dict(
        files=len(records), total_bytes=sum(row["size_bytes"] for row in records),
        content_sha256=hashlib.sha256(
            json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(), records=records,
    )
    (analysis / "artifact_manifest.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def verify(action_root: Path, video_root: Path, labels_path: Path, analysis: Path):
    labels = load_labels(labels_path)
    metadata_paths = sorted((action_root / "metadata").glob("*.json"))
    state_paths = sorted((action_root / "states").glob("*.npz"))
    video_metadata_paths = sorted((video_root / "metadata").glob("*.json"))
    assert len(labels) == len(metadata_paths) == len(state_paths) == len(video_metadata_paths) == 295
    assert inspect.signature(FastWAM.infer_action).parameters["action_feature_layers"].default is None
    task_counts, episode_keys, max_replay = Counter(), set(), 0.0
    for metadata_path in metadata_paths:
        metadata = json.loads(metadata_path.read_text())
        identity = metadata_path.stem
        assert metadata["state_id"] == identity
        assert tuple(metadata["action_feature_layers"]) == ACTION_FEATURE_LAYERS
        assert metadata["action_representation"] == ACTION_REPRESENTATION
        assert tuple(metadata["velocity_stat_names"]) == VELOCITY_STAT_NAMES
        assert tuple(metadata["action_feature_shape"]) == (5, 1024)
        assert tuple(metadata["velocity_stats_shape"]) == (4, 7)
        assert metadata["first_action_sigma"] == 1.0
        assert metadata["first_action_timestep"] == 1000.0
        assert {float(key): int(value) for key, value in metadata["labels"].items()} == labels[identity]
        feature_path = action_root / "states" / f"{identity}.npz"
        assert Path(metadata["feature_file"]) == feature_path
        assert sha256(feature_path) == metadata["feature_sha256"]
        observation_path = Path(metadata["observation_file"])
        assert sha256(observation_path) == metadata["observation_sha256"]
        assert sha256(Path(metadata["source_video_feature"])) == metadata["source_video_feature_sha256"]
        assert Path(metadata["source_video_metadata"]) == (
            video_root / "metadata" / f"{identity}.json"
        ).resolve()
        with np.load(feature_path, allow_pickle=False) as arrays, np.load(
            observation_path, allow_pickle=False
        ) as observation:
            assert arrays["action_pooled"].shape == (5, 1024)
            assert arrays["first_velocity_stats"].shape == (4, 7)
            np.testing.assert_array_equal(
                arrays["normalized_proprio"], observation["normalized_proprio"]
            )
            np.testing.assert_array_equal(arrays["raw_proprio"], observation["raw_proprio"])
            assert all(np.isfinite(arrays[name]).all() for name in arrays.files)
        sampling = metadata["sampling"]
        assert sampling["start_sigma"] == 1.0
        assert sampling["requested_nfe"] == sampling["actual_nfe"] == 10
        assert metadata["input_hashes"]["noise"] == sampling["initial_noise_hash"]
        assert metadata["full_nfe_replay_rmse"] <= 0.001
        max_replay = max(max_replay, metadata["full_nfe_replay_rmse"])
        key = f"{metadata['suite_name']}:task{int(metadata['task_id']):02d}"
        task_counts[key] += 1
        episode_keys.add((metadata["suite_name"], metadata["task_id"], metadata["episode_id"]))
    assert len(task_counts) == 12
    assert Counter(task_counts.values()) == Counter({24: 10, 23: 1, 32: 1})
    assert len(episode_keys) == 37
    raw = json.loads((action_root / "RAW_COMPLETE.json").read_text())
    preflight = json.loads((action_root / "PREFLIGHT_COMPLETE.json").read_text())
    assert raw["states"] == raw["expected_states"] == 295
    assert raw["first_action_sigma"] == 1.0
    assert len(preflight["states"]) == 2 and preflight["first_action_sigma"] == 1.0

    predictions = read_csv(analysis / "predictions.csv")
    folds = read_csv(analysis / "fold_metrics.csv")
    aggregate = read_csv(analysis / "aggregate_metrics.csv")
    names = [row["name"] for row in feature_catalog()]
    assert len(predictions) == len(names) * 295
    assert len(folds) == len(names) * 12 and len(aggregate) == len(names)
    by_feature = defaultdict(list)
    for row in predictions:
        by_feature[row["feature"]].append(row)
        expected_task = f"{row['suite_name']}:task{int(row['task_id']):02d}"
        assert row["held_out_task"] == expected_task
        identity = row["state_id"]
        assert int(row["target_nstar"]) == labels[identity][PRIMARY_TOLERANCE]
    aggregate_by_feature = {row["feature"]: row for row in aggregate}
    for name in names:
        rows = by_feature[name]
        assert len(rows) == 295 and len({row["state_id"] for row in rows}) == 295
        values = metric_values(
            [int(row["target_nstar"]) for row in rows],
            [float(row["prediction_continuous"]) for row in rows],
        )
        for field, value in values.items():
            assert abs(float(aggregate_by_feature[name][field]) - value) < 1e-12
    for row in folds:
        assert int(row["train_tasks"]) == 11
        assert int(row["train_states"]) + int(row["test_states"]) == 295
        assert int(row["test_states"]) == task_counts[row["held_out_task"]]
        selected = [item for item in by_feature[row["feature"]] if item["held_out_task"] == row["held_out_task"]]
        values = metric_values(
            [int(item["target_nstar"]) for item in selected],
            [float(item["prediction_continuous"]) for item in selected],
        )
        for field, value in values.items():
            assert abs(float(row[field]) - value) < 1e-12
    summary = json.loads((analysis / "summary.json").read_text())
    assert summary["states"] == 295 and summary["tasks"] == 12
    assert summary["split"] == "leave_one_task_out"
    assert summary["no_random_state_split"] and summary["no_oracle_rerun"]
    assert summary["no_adaptive_sampler_implemented"] and summary["no_policy_weight_updates"]
    result = dict(
        passed=True, states=295, tasks=12, episodes=37,
        feature_families=len(names), predictions_checked=len(predictions),
        folds_checked=len(folds), max_full_nfe_replay_rmse=max_replay,
        unchanged_labels=True, action_sigma_one=True, no_task_leakage=True,
        default_policy_api_opt_in=True, no_oracle_rerun=True,
        no_adaptive_sampler=True,
    )
    (analysis / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    manifest = artifact_manifest(action_root, analysis)
    result["artifact_manifest_files"] = manifest["files"]
    result["artifact_manifest_content_sha256"] = manifest["content_sha256"]
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action-features", type=Path, required=True)
    parser.add_argument("--video-features", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    args = parser.parse_args()
    verify(args.action_features, args.video_features, args.labels, args.analysis)
