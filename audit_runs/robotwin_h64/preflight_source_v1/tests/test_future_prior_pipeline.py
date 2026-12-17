from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.libero.run_future_prior_pipeline import manager_command, phase_spec, verify_pilot


def test_pilot_and_full_have_fixed_unselected_episode_coverage(tmp_path):
    _, pilot_tasks, pilot_trials = phase_spec(ROOT, "pilot")
    _, full_tasks, full_trials = phase_spec(ROOT, "full")
    assert pilot_tasks == [("libero_10", 0)] and pilot_trials == 1
    assert len(full_tasks) == 12 and full_trials == 3
    for phase in ("pilot", "full"):
        command = manager_command(ROOT, tmp_path / "assets", tmp_path / "output", phase)
        for required in ("EVALUATION.replan_steps=16", "EVALUATION.num_inference_steps=10",
                         "EVALUATION.compile_action_infer=true", "FUTURE_PRIOR.enabled=true",
                         "AUDIT.enabled=false", "ORACLE_DYNAMIC_N.enabled=false", "ADAPTIVE_INTEGRATION.enabled=false"):
            assert required in command
        assert not any("target_success" in value for value in command)


@pytest.mark.parametrize("kind", ["invalid_phase", "missing_pilot", "existing_output"])
def test_shell_rejects_invalid_launch_before_any_python_or_gpu_work(tmp_path, kind):
    output = tmp_path / "output"
    if kind == "existing_output":
        output.mkdir()
    command = ["bash", str(ROOT / "scripts/run_future_prior_pipeline.sh"), str(tmp_path / "absent_source"),
               "absent_assets", "absent_smoke", str(output), "bad" if kind == "invalid_phase" else
               ("full" if kind == "missing_pilot" else "pilot")]
    result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    assert result.returncode == 2
    assert "Traceback" not in result.stderr
    assert output.exists() == (kind == "existing_output")


def test_pilot_is_not_accepted_from_a_marker_without_evidence(tmp_path):
    marker = {"phase": "pilot", "episodes": 1, "transitions": 10,
              "collection_source_sha256": "source", "smoke_result_sha256": "smoke",
              "pipeline_outputs_verified": True, "artifacts": {}}
    (tmp_path / "PILOT_COMPLETE.json").write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="omits required artifacts"):
        verify_pilot(tmp_path, "source", "smoke")
    with pytest.raises(ValueError, match="mismatched"):
        verify_pilot(tmp_path, "different_source", "smoke")
