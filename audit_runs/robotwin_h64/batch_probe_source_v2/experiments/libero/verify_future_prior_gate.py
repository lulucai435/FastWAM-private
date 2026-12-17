"""Fail-closed, read-only admission gate for future E16 collection jobs.

This is an implementation gate, not a scientific success test. It cannot turn a
failed smoke run into a passed one, and does not grant cluster-job authorization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


REFERENCE_SOURCE = "4e6edc5811b753f580c0e730b36cb45366555c329d943a1c84f5f587255ee0fd"
VALIDATED_SOURCE = "ed4f861c8e260c31b50c3ec983f0350076c00b54286b4f67ca05200e68936b0f"
CHECKPOINT = "1000437cfcf55c000094f79a2600634c502bcb5b492476b94bf8509883a49579"
STATS = "30f81ad7d5076e97323e3328bce003e01a04cb21327b5bacd21bb72846768638"
THRESHOLDS = {"velocity_relative_l2": 0.02, "velocity_max_abs": 0.25, "logged_action_rmse": 0.001}
COMMON_CHECKS = {
    "all_seed_equivalence_checks", "only_future_video_queries", "one_video_head_per_seed",
    "zero_extra_action_queries", "zero_text_embedding_recomputations", "reference_has_two_slots",
    "cache_unchanged", "conditioning_unchanged", "cache_survives_next_plan", "conditioning_survives_next_plan",
    "buffer_lifetime_sentinel_is_different", "rng_unchanged", "export_action_bitwise_unchanged",
    "after_probe_action_bitwise_unchanged", "normal_action_nfe_10", "unmodified_same_mode_action_reproduced",
}


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def manifest_files(path: Path, *, verify_root: Path | None = None):
    manifest = json.loads(path.read_text())
    if hashlib.sha256(json.dumps(manifest["files"], sort_keys=True).encode()).hexdigest() != manifest["content_sha256"]:
        raise ValueError("Invalid source manifest content hash")
    files = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
    if len(files) != len(manifest["files"]):
        raise ValueError("Duplicate source manifest entry")
    if verify_root is not None:
        for name, digest in files.items():
            file = verify_root / name
            if not file.resolve().is_relative_to(verify_root.resolve()) or sha256(file) != digest:
                raise ValueError(f"Changed or escaping collection source: {name}")
    return manifest, files


def require_error(error, *, rmse=None, relative=None, absolute=None):
    if error.get("finite") is not True:
        raise ValueError("Nonfinite or missing numerical evidence")
    for key in ("rmse", "max_abs", "relative_l2"):
        if not math.isfinite(error[key]) or error[key] < 0:
            raise ValueError("Invalid numerical evidence")
    for key, bound in (("rmse", rmse), ("relative_l2", relative), ("max_abs", absolute)):
        if bound is not None and error[key] > bound:
            raise ValueError(f"Numerical gate failed: {key}")


def verify(smoke_root: Path, collection_source: Path) -> dict:
    marker = json.loads((smoke_root / "GPU_SMOKE_COMPLETE.json").read_text())
    result_file = smoke_root / "RUN_RESULT.json"
    if marker.get("passed") is not True or marker["result_sha256"] != sha256(result_file):
        raise ValueError("No matching passed GPU smoke marker")
    result = json.loads(result_file.read_text())
    expected = {"kind": "single_state_implementation_validation_not_residual_audit", "passed": True,
                "validation_protocol": "v2_same_mode_frozen_A_plus_original_compiled_log",
                "e10_residual_pairing_rejected": True, "checkpoint_sha256": CHECKPOINT,
                "stats_sha256": STATS, "thresholds": THRESHOLDS, "reference_source_sha256": REFERENCE_SOURCE}
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError("Smoke result failed or used a different protocol/asset/tolerance")
    modes = result["modes"]
    if len(modes) != 2 or [mode["compiled_action_inference"] for mode in modes] != [False, True]:
        raise ValueError("Both execution modes must be tested exactly once")
    for mode in modes:
        required = COMMON_CHECKS | ({"logged_action_reproduced"} if mode["compiled_action_inference"] else set())
        if mode["passed"] is not True or set(mode["checks"]) != required or any(v is not True for v in mode["checks"].values()):
            raise ValueError("An implementation invariant is missing or failed")
        require_error(mode["same_mode_reference_error"], rmse=THRESHOLDS["logged_action_rmse"])
        require_error(mode["export_action_error"], rmse=0, absolute=0)
        require_error(mode["after_probe_action_error"], rmse=0, absolute=0)
        if mode["compiled_action_inference"]:
            require_error(mode["logged_action_error"], rmse=THRESHOLDS["logged_action_rmse"])
        if [row["seed"] for row in mode["seeds"]] != [0, 1, 2, 3]:
            raise ValueError("Incomplete seed coverage")
        for row in mode["seeds"]:
            require_error(row["velocity_equivalence_error"], relative=0.02, absolute=0.25)
            if row["within_predeclared_tolerance"] is not True:
                raise ValueError("A probe failed")
        if mode["measured_calls"]["probe"] != {"video_queries": [98] * 120, "video_heads": [98] * 4,
                                                 "action_queries": [], "text_embedding": []}:
            raise ValueError("Wrong measured probe NFE/query counts")
    reference_path = smoke_root / "frozen_reference/REFERENCE_ACTIONS.json"
    if sha256(reference_path) != result["reference_actions_sha256"]:
        raise ValueError("Frozen reference artifact changed")
    reference = json.loads(reference_path.read_text())
    if (reference["source_sha256"] != REFERENCE_SOURCE or reference["checkpoint_sha256"] != CHECKPOINT
            or reference["stats_sha256"] != STATS or reference["actual_nfe"] != {"0": 10, "1": 10}):
        raise ValueError("Unmatched frozen reference")
    smoke_manifest, validated_files = manifest_files(smoke_root / "SOURCE_MANIFEST.json")
    if smoke_manifest["content_sha256"] != VALIDATED_SOURCE:
        raise ValueError("Not the reviewed v2 implementation-smoke source")
    current_manifest, current_files = manifest_files(collection_source / "SOURCE_MANIFEST.json", verify_root=collection_source)
    # The collector/postprocessor may be developed after the implementation smoke,
    # but all model/preprocessing source and probe arithmetic must be unchanged.
    protected = {name for name in validated_files if name.startswith(("src/", "configs/model/", "configs/data/", "configs/task/"))}
    protected.update(("experiments/libero/future_prior_probe.py", "experiments/libero/validate_future_prior_probe.py",
                      "experiments/libero/eval_libero_single.py"))
    if not protected.issubset(validated_files):
        raise ValueError("Incomplete validated-source manifest")
    if any(current_files.get(name) != validated_files.get(name) for name in protected):
        raise ValueError("Model/preprocessing/probe code changed after GPU validation")
    return {"implementation_gate_passed": True, "smoke_result_sha256": sha256(result_file),
            "validated_source_sha256": smoke_manifest["content_sha256"],
            "collection_source_sha256": current_manifest["content_sha256"],
            "protected_files": len(protected), "does_not_authorize_job_submission": True,
            "experiment_B_complete": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.smoke, args.source), indent=2))


if __name__ == "__main__":
    main()
