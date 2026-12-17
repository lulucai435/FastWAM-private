from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.libero import verify_future_prior_gate as gate


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    smoke, source = tmp_path / "synthetic-smoke", tmp_path / "synthetic-source"
    files = []
    for name in ("src/model.py", "experiments/libero/future_prior_probe.py",
                 "experiments/libero/validate_future_prior_probe.py", "experiments/libero/eval_libero_single.py"):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic fixture only\n")
        files.append({"path": name, "sha256": gate.sha256(path)})
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    monkeypatch.setattr(gate, "VALIDATED_SOURCE", digest)
    manifest = {"content_sha256": digest, "files": files}
    save_json(source / "SOURCE_MANIFEST.json", manifest)
    save_json(smoke / "SOURCE_MANIFEST.json", manifest)
    reference = {"source_sha256": gate.REFERENCE_SOURCE, "checkpoint_sha256": gate.CHECKPOINT,
                 "stats_sha256": gate.STATS, "actual_nfe": {"0": 10, "1": 10}}
    ref_path = smoke / "frozen_reference/REFERENCE_ACTIONS.json"
    save_json(ref_path, reference)
    error = {"finite": True, "rmse": 0.0, "max_abs": 0.0, "relative_l2": 0.0}
    modes = []
    for compiled in (False, True):
        checks = {key: True for key in gate.COMMON_CHECKS}
        if compiled:
            checks["logged_action_reproduced"] = True
        modes.append({"passed": True, "compiled_action_inference": compiled, "checks": checks,
                      "same_mode_reference_error": dict(error), "export_action_error": dict(error),
                      "after_probe_action_error": dict(error), "logged_action_error": dict(error),
                      "seeds": [{"seed": seed, "velocity_equivalence_error": dict(error),
                                 "within_predeclared_tolerance": True} for seed in range(4)],
                      "measured_calls": {"probe": {"video_queries": [98] * 120, "video_heads": [98] * 4,
                                                    "action_queries": [], "text_embedding": []}}})
    result = {"kind": "single_state_implementation_validation_not_residual_audit", "passed": True,
              "validation_protocol": "v2_same_mode_frozen_A_plus_original_compiled_log",
              "e10_residual_pairing_rejected": True, "checkpoint_sha256": gate.CHECKPOINT,
              "stats_sha256": gate.STATS, "thresholds": gate.THRESHOLDS.copy(),
              "reference_source_sha256": gate.REFERENCE_SOURCE, "reference_actions_sha256": gate.sha256(ref_path),
              "modes": modes}

    def write_result():
        save_json(smoke / "RUN_RESULT.json", result)
        save_json(smoke / "GPU_SMOKE_COMPLETE.json", {"passed": True, "result_sha256": gate.sha256(smoke / "RUN_RESULT.json")})

    write_result()
    return smoke, source, result, write_result


def test_complete_synthetic_gate_has_no_authorization_or_scientific_completion_claim(artifacts):
    smoke, source, _, _ = artifacts
    result = gate.verify(smoke, source)
    assert result["implementation_gate_passed"]
    assert result["does_not_authorize_job_submission"]
    assert not result["experiment_B_complete"]


@pytest.mark.parametrize("failure", ["overall", "omitted_check", "numerical", "tolerance", "calls", "seed", "mode"])
def test_false_passed_marker_cannot_override_bad_evidence(artifacts, failure):
    smoke, source, result, write_result = artifacts
    if failure == "overall": result["passed"] = False
    elif failure == "omitted_check": result["modes"][0]["checks"].pop("cache_unchanged")
    elif failure == "numerical": result["modes"][0]["same_mode_reference_error"]["rmse"] = 0.003
    elif failure == "tolerance": result["thresholds"]["logged_action_rmse"] = 0.01
    elif failure == "calls": result["modes"][1]["measured_calls"]["probe"]["action_queries"].append(32)
    elif failure == "seed": result["modes"][0]["seeds"].pop()
    elif failure == "mode": result["modes"].pop()
    write_result()  # marker matches this changed JSON; semantic checks must still fail
    with pytest.raises(ValueError):
        gate.verify(smoke, source)


def test_changed_model_code_invalidates_prior_smoke_even_with_fresh_manifest(artifacts):
    smoke, source, _, _ = artifacts
    path = source / "src/model.py"
    path.write_text("changed implementation\n")
    manifest = json.loads((source / "SOURCE_MANIFEST.json").read_text())
    manifest["files"][0]["sha256"] = gate.sha256(path)
    manifest["content_sha256"] = hashlib.sha256(json.dumps(manifest["files"], sort_keys=True).encode()).hexdigest()
    save_json(source / "SOURCE_MANIFEST.json", manifest)
    with pytest.raises(ValueError, match="changed after GPU"):
        gate.verify(smoke, source)


def test_changed_reference_artifact_is_rejected(artifacts):
    smoke, source, _, _ = artifacts
    (smoke / "frozen_reference/REFERENCE_ACTIONS.json").write_text("{}")
    with pytest.raises(ValueError, match="reference artifact changed"):
        gate.verify(smoke, source)


def test_real_failed_v1_is_not_an_admissible_collection_gate():
    v1 = Path("/data/ckpt/FastWAM/audits/20260919_future_probe_validation_v1")
    if not v1.is_dir():
        pytest.skip("Optional real v1 artifact is not on this host")
    with pytest.raises((FileNotFoundError, ValueError)):
        gate.verify(v1, ROOT / "audit_runs/future_prior_probe_20260919_v2/source")
