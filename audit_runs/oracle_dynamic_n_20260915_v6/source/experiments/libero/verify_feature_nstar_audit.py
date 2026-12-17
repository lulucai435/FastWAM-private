"""Independent integrity and metric checks for the feature-to-N* audit."""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from analyze_feature_nstar_audit import (
    BASELINE_SIGNALS, PRIMARY_TOLERANCE, build_drift_rows, finite_spearman,
    signal_catalog,
)
from extract_feature_nstar_audit import FEATURE_LAYERS, LABEL_TOLERANCES, REPRESENTATIONS, load_labels
from fastwam.models.wan22.fastwam import FastWAM


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_artifact_manifest(features: Path, analysis: Path):
    records = []
    for scope, root in (("features", features), ("analysis", analysis)):
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            if path == analysis / "artifact_manifest.json":
                continue
            records.append(dict(
                scope=scope,
                path=str(path.relative_to(root)),
                size_bytes=path.stat().st_size,
                sha256=sha256(path),
            ))
    content_sha256 = hashlib.sha256(
        json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    payload = dict(
        feature_root=str(features.resolve()), analysis_root=str(analysis.resolve()),
        files=len(records), total_bytes=sum(record["size_bytes"] for record in records),
        content_sha256=content_sha256, records=records,
    )
    (analysis / "artifact_manifest.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def verify(features: Path, labels_path: Path, analysis: Path):
    labels = load_labels(labels_path)
    metadata_paths = sorted((features / "metadata").glob("*.json"))
    feature_paths = sorted((features / "states").glob("*.npz"))
    assert len(labels) == len(metadata_paths) == len(feature_paths) == 295
    assert inspect.signature(FastWAM.infer_action).parameters["video_feature_layers"].default is None
    episodes = {}
    max_replay = 0.0
    token_counts = set()
    for metadata_path in metadata_paths:
        metadata = json.loads(metadata_path.read_text())
        identity = metadata["state_id"]
        assert identity == metadata_path.stem
        assert tuple(metadata["feature_layers"]) == FEATURE_LAYERS
        assert tuple(metadata["feature_representations"]) == REPRESENTATIONS
        assert tuple(metadata["feature_shape"]) == (5, 3, 3072)
        assert {float(key): value for key, value in metadata["labels"].items()} == labels[identity]
        feature_path = Path(metadata["feature_file"])
        assert feature_path == features / "states" / f"{identity}.npz"
        assert sha256(feature_path) == metadata["feature_sha256"]
        observation_path = Path(metadata["observation_file"])
        assert sha256(observation_path) == metadata["observation_sha256"]
        with np.load(feature_path, allow_pickle=False) as arrays, np.load(observation_path, allow_pickle=False) as observation:
            assert arrays["pooled"].shape == (5, 3, 3072)
            assert arrays["pooled"].dtype == np.float32 and np.isfinite(arrays["pooled"]).all()
            np.testing.assert_array_equal(arrays["normalized_proprio"], observation["normalized_proprio"])
            np.testing.assert_array_equal(arrays["raw_proprio"], observation["raw_proprio"])
        episode_path = Path(metadata["source_episode"])
        if episode_path not in episodes:
            episodes[episode_path] = json.loads(episode_path.read_text())
        replan = episodes[episode_path]["replans"][metadata["control_chunk_index"]]
        baseline = replan["baseline"]
        sampling = metadata["sampling"]
        assert sampling["start_sigma"] == 1.0
        assert sampling["requested_nfe"] == sampling["actual_nfe"] == 10
        assert sampling["timesteps"] == baseline["timesteps"]
        assert sampling["deltas"] == baseline["deltas"]
        baseline_noise = np.asarray(baseline["initial_noise"], dtype=np.float32)
        noise_hash = hashlib.sha256(str(baseline_noise.shape).encode() + np.ascontiguousarray(baseline_noise).tobytes()).hexdigest()
        assert sampling["initial_noise_hash"] == noise_hash == metadata["input_hashes"]["noise"]
        assert 0.0 <= metadata["full_nfe_replay_rmse"] <= 0.001
        max_replay = max(max_replay, metadata["full_nfe_replay_rmse"])
        token_counts.add(metadata["video_token_count"])
    assert len(episodes) == 37
    raw_marker = json.loads((features / "RAW_COMPLETE.json").read_text())
    preflight = json.loads((features / "PREFLIGHT_COMPLETE.json").read_text())
    assert raw_marker["states"] == raw_marker["expected_states"] == 295
    assert tuple(raw_marker["feature_layers"]) == FEATURE_LAYERS
    assert tuple(raw_marker["representations"]) == REPRESENTATIONS
    assert set(preflight["states"]) == {
        "libero_10_task00_episode000_chunk0000",
        "libero_spatial_task00_episode000_chunk0000",
    }

    independently_built = build_drift_rows(features)
    with (analysis / "per_state_drift.csv").open(newline="") as stream:
        saved_rows = list(csv.DictReader(stream))
    assert len(independently_built) == len(saved_rows) == 258
    saved_by_id = {row["state_id"]: row for row in saved_rows}
    numeric_fields = [item["signal"] for item in signal_catalog()] + [
        f"nstar_{tolerance:g}" for tolerance in LABEL_TOLERANCES
    ]
    for row in independently_built:
        saved = saved_by_id[row["state_id"]]
        for field in numeric_fields:
            assert abs(float(saved[field]) - float(row[field])) < 1e-10, (row["state_id"], field)

    with (analysis / "global_signal_summary.csv").open(newline="") as stream:
        summaries = list(csv.DictReader(stream))
    assert len(summaries) == len(signal_catalog()) * len(LABEL_TOLERANCES)
    for summary in summaries:
        signal, tolerance = summary["signal"], float(summary["tolerance"])
        rho, _p = finite_spearman(
            [row[signal] for row in independently_built],
            [row[f"nstar_{tolerance:g}"] for row in independently_built],
        )
        assert abs(float(summary["spearman_rho"]) - rho) < 1e-10
    machine = json.loads((analysis / "summary.json").read_text())
    assert machine["states_with_features"] == 295
    assert machine["consecutive_drift_states"] == 258
    assert machine["tasks"] == 12 and machine["suites"] == 4
    assert machine["primary_tolerance"] == PRIMARY_TOLERANCE
    assert machine["no_selector_trained"] and machine["no_adaptive_nfe_implemented"]
    assert machine["no_oracle_rerun"]
    result = dict(
        passed=True, feature_states=295, consecutive_states=258, episodes=37,
        tasks=12, suites=4, pooled_values_checked=295 * 5 * 3 * 3072,
        drift_values_checked=258 * len(numeric_fields),
        global_correlations_checked=len(summaries),
        feature_layers=FEATURE_LAYERS, representations=REPRESENTATIONS,
        video_token_counts=sorted(token_counts), max_full_nfe_replay_rmse=max_replay,
        default_policy_signature_unchanged=True, existing_labels_unchanged=True,
        no_selector_or_adaptive_nfe=True,
    )
    (analysis / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    manifest = write_artifact_manifest(features, analysis)
    result["artifact_manifest_files"] = manifest["files"]
    result["artifact_manifest_content_sha256"] = manifest["content_sha256"]
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    args = parser.parse_args()
    verify(args.features, args.labels, args.analysis)
