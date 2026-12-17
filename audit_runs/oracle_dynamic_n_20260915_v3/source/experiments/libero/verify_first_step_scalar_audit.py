"""Independent integrity and metric verification for first-step scalar audit."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from analyze_first_step_scalar_audit import PRIMARY_TOLERANCE, TOLERANCES, compute_scores, score_catalog
from extract_first_step_scalar_audit import ACTION_FEATURE_LAYERS, MODEL_SOURCE_HASHES
from extract_feature_nstar_audit import load_labels


def sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def finite_spearman(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    value = spearmanr(x, y).statistic
    return None if not np.isfinite(value) else float(value)


def manifest(feature_root, analysis):
    records = []
    for scope, root in (("features", feature_root), ("analysis", analysis)):
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            if path == analysis / "artifact_manifest.json":
                continue
            records.append(dict(
                scope=scope, path=str(path.relative_to(root)),
                size_bytes=path.stat().st_size, sha256=sha256(path),
            ))
    payload = dict(
        files=len(records), total_bytes=sum(row["size_bytes"] for row in records), records=records,
        content_sha256=hashlib.sha256(
            json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    )
    (analysis / "artifact_manifest.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def verify(feature_root: Path, previous_root: Path, labels_path: Path, analysis: Path, source: Path):
    labels = load_labels(labels_path)
    metadata_paths = sorted((feature_root / "metadata").glob("*.json"))
    feature_paths = sorted((feature_root / "states").glob("*.npz"))
    assert len(labels) == len(metadata_paths) == len(feature_paths) == 295
    for relative, expected in MODEL_SOURCE_HASHES.items():
        assert sha256(source / relative) == expected
    tasks, episodes, max_replay, max_pooled = Counter(), set(), 0.0, 0.0
    independently_scored = {}
    expected_schema = {
        "first_velocity", "first_clean_action", "hidden_pooled",
        "hidden_rms", "hidden_token_dispersion",
    }
    for metadata_path in metadata_paths:
        metadata = json.loads(metadata_path.read_text())
        identity = metadata_path.stem
        assert metadata["state_id"] == identity
        assert {float(key): int(value) for key, value in metadata["labels"].items()} == labels[identity]
        assert metadata["first_action_sigma"] == 1.0
        assert metadata["first_action_timestep"] == 1000.0
        assert tuple(metadata["action_feature_layers"]) == ACTION_FEATURE_LAYERS
        assert not metadata["hidden_tokens_stored"]
        assert metadata["extra_action_dit_forwards"] == 0
        assert metadata["captured_existing_first_forward_calls"] == 1
        assert metadata["sampling"]["requested_nfe"] == metadata["sampling"]["actual_nfe"] == 10
        assert metadata["sampling"]["initial_noise_hash"] == metadata["input_hashes"]["noise"]
        assert metadata["model_source_hashes"] == MODEL_SOURCE_HASHES
        feature_path = feature_root / "states" / f"{identity}.npz"
        assert Path(metadata["feature_file"]) == feature_path
        assert sha256(feature_path) == metadata["feature_sha256"]
        previous_metadata_path = previous_root / "metadata" / f"{identity}.json"
        assert Path(metadata["source_previous_metadata"]) == previous_metadata_path
        previous_metadata = json.loads(previous_metadata_path.read_text())
        assert metadata["input_hashes"] == previous_metadata["input_hashes"]
        previous_path = previous_root / "states" / f"{identity}.npz"
        assert Path(metadata["source_previous_feature"]) == previous_path
        assert sha256(previous_path) == metadata["source_previous_feature_sha256"]
        episode = json.loads(Path(metadata["source_episode"]).read_text())
        replan = episode["replans"][metadata["control_chunk_index"]]
        noise = np.asarray(replan["baseline"]["initial_noise"], dtype=np.float32)
        with np.load(feature_path, allow_pickle=False) as arrays, np.load(previous_path, allow_pickle=False) as previous:
            assert set(arrays.files) == expected_schema
            assert arrays["first_velocity"].shape == arrays["first_clean_action"].shape == (32, 7)
            assert arrays["hidden_pooled"].shape == (5, 1024)
            assert arrays["hidden_rms"].shape == arrays["hidden_token_dispersion"].shape == (5,)
            assert all(np.isfinite(arrays[name]).all() for name in arrays.files)
            # Independent sigma=1 reconstruction using the verified released sign.
            np.testing.assert_allclose(
                arrays["first_clean_action"], noise - arrays["first_velocity"], rtol=1e-6, atol=2e-6
            )
            pooled_error = float(np.sqrt(np.mean(
                (arrays["hidden_pooled"].astype(float) - previous["action_pooled"].astype(float)) ** 2
            )))
            assert abs(pooled_error - metadata["previous_pooled_replay_rmse"]) < 1e-12
            independently_scored[identity] = compute_scores(arrays)
        assert metadata["full_nfe_replay_rmse"] <= 0.001
        max_replay = max(max_replay, metadata["full_nfe_replay_rmse"])
        max_pooled = max(max_pooled, metadata["previous_pooled_replay_rmse"])
        task = f"{metadata['suite_name']}:task{int(metadata['task_id']):02d}"
        tasks[task] += 1
        episodes.add((metadata["suite_name"], metadata["task_id"], metadata["episode_id"]))
    assert len(tasks) == 12 and Counter(tasks.values()) == Counter({24: 10, 23: 1, 32: 1})
    assert len(episodes) == 37
    raw = json.loads((feature_root / "RAW_COMPLETE.json").read_text())
    assert raw["states"] == raw["expected_states"] == 295
    assert raw["extra_action_dit_forwards"] == 0 and not raw["hidden_tokens_stored"]
    assert raw["oracle_rerun"] is False and raw["fastwam_modified_for_this_audit"] is False

    per_state = read_csv(analysis / "per_state_scores.csv")
    assert len(per_state) == 295 and {row["state_id"] for row in per_state} == set(labels)
    names = [row["score"] for row in score_catalog()]
    assert len(names) == 24
    for row in per_state:
        identity = row["state_id"]
        for score in names:
            assert abs(float(row[score]) - independently_scored[identity][score]) < 1e-12
        for tolerance in TOLERANCES:
            assert int(row[f"nstar_{tolerance:g}"]) == labels[identity][tolerance]
    sensitivity = read_csv(analysis / "scalar_sensitivity.csv")
    assert len(sensitivity) == 24 * 3
    by_score_tolerance = {(row["score"], float(row["tolerance"])): row for row in sensitivity}
    for score in names:
        for tolerance in TOLERANCES:
            expected = finite_spearman(
                [float(row[score]) for row in per_state],
                [int(row[f"nstar_{tolerance:g}"]) for row in per_state],
            )
            saved = by_score_tolerance[(score, tolerance)]["global_spearman_rho"]
            assert expected is not None and abs(float(saved) - expected) < 1e-12
    ranking = read_csv(analysis / "primary_ranking.csv")
    assert len(ranking) == 24
    absolute = [abs(float(row["global_spearman_rho"])) for row in ranking]
    assert absolute == sorted(absolute, reverse=True)
    assert {row["score"] for row in ranking} == set(names)
    assert len(read_csv(analysis / "top_per_task_correlations.csv")) == 5 * 12
    assert len(read_csv(analysis / "top_suite_correlations.csv")) == 5 * 4
    assert len(read_csv(analysis / "difficulty_bin_distributions.csv")) == 5 * 3
    assert len(read_csv(analysis / "auroc.csv")) == 24 * 2
    summary = json.loads((analysis / "summary.json").read_text())
    assert summary["states"] == 295 and summary["tasks"] == 12
    assert summary["predeclared_scores"] == 24
    assert summary["no_predictor_fit"] and summary["no_threshold_tuning"]
    assert summary["no_score_combination"] and summary["no_oracle_rerun"]
    assert summary["no_adaptive_sampler"] and summary["extra_action_dit_forwards"] == 0
    result = dict(
        passed=True, states=295, tasks=12, episodes=37, predeclared_scores=24,
        scalar_values_checked=295 * 24, correlations_checked=24 * 3,
        max_full_nfe_replay_rmse=max_replay,
        max_previous_pooled_replay_rmse=max_pooled,
        hidden_tokens_stored=False, extra_action_dit_forwards=0,
        labels_unchanged=True, input_hashes_match_previous=True,
        oracle_rerun=False, fastwam_source_unchanged=True,
        predictor_fit=False, threshold_tuned=False, adaptive_sampler=False,
    )
    (analysis / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    artifact = manifest(feature_root, analysis)
    result["artifact_manifest_files"] = artifact["files"]
    result["artifact_manifest_content_sha256"] = artifact["content_sha256"]
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--previous-action-features", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    verify(args.features, args.previous_action_features, args.labels, args.analysis, args.source)
