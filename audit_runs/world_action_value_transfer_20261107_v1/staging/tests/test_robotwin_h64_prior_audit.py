"""Structural tests for the full-weight audit runner, not full-weight evidence."""
from pathlib import Path
import json
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.robotwin.audit_h64_prior import audit
from test_future_prior_probe import tiny_model


def test_audit_measures_one_pass_and_copied_tail(tiny_model):
    model, kwargs, _ = tiny_model
    model.vae.temporal_downsample_factor = 4
    result = audit(model, dict(kwargs, action_horizon=64, sigma_shift=5.0), expected_action_dim=7)
    assert result["passed"], result["checks"]
    assert len(result["normalized_e24_tail"]) == 40
    assert result["normalized_e24_tail"] == result["normalized_action"][24:64]
    assert not result["policy_quality_verified"]
    assert not result["prior_reuse_enabled"]


@pytest.mark.parametrize("overrides", [
    {"action_horizon": 32}, {"num_inference_steps": 5}, {"sigma_shift": 1.0},
    {"start_sigma": 0.5}, {"compile_action_infer": True},
])
def test_audit_rejects_changed_controls(tiny_model, overrides):
    model, kwargs, _ = tiny_model
    with pytest.raises(ValueError):
        audit(model, dict(kwargs, action_horizon=64, sigma_shift=5.0) | overrides,
              expected_action_dim=7)


def test_production_dimension_guard(tiny_model):
    model, kwargs, _ = tiny_model
    with pytest.raises(ValueError, match="dimension"):
        audit(model, dict(kwargs, action_horizon=64, sigma_shift=5.0))


def test_nonfinite_actions_fail_with_serializable_evidence(tiny_model, monkeypatch):
    model, kwargs, _ = tiny_model
    model.vae.temporal_downsample_factor = 4
    original = model.infer_action
    def corrupt(**options):
        result = original(**options)
        if options.get("future_video_noise") is not None:
            result["action"][0, 0] = torch.nan
        return result
    monkeypatch.setattr(model, "infer_action", corrupt)
    result = audit(model, dict(kwargs, action_horizon=64, sigma_shift=5.0), expected_action_dim=7)
    assert not result["passed"]
    assert not result["checks"]["action_numerical_equivalence"]
    assert result["normalized_action"] is None
    json.dumps(result, allow_nan=False)
