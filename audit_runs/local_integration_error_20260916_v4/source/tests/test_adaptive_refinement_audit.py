from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path
import json

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "libero"))

from adaptive_refinement_audit import build_zero_filled_action_prior, run_oracle_grid
from analyze_adaptive_refinement_audit import analyze, _paired_warm_rows, _representative_episodes
from fastwam.models.wan22.schedulers.scheduler_continuous import (
    WanContinuousFlowMatchScheduler,
)


def test_full_schedule_is_noise_to_clean() -> None:
    scheduler = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=5.0)
    timesteps, deltas = scheduler.build_inference_schedule(
        num_inference_steps=10,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert timesteps.shape == (10,)
    assert deltas.shape == (10,)
    assert timesteps[0].item() == pytest.approx(1000.0)
    assert deltas.sum().item() == pytest.approx(-1.0)
    assert torch.all(deltas < 0)


@pytest.mark.parametrize("start_sigma", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_truncated_schedule_starts_at_requested_flow_sigma(start_sigma: float) -> None:
    scheduler = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=5.0)
    timesteps, deltas = scheduler.build_inference_schedule(
        num_inference_steps=4,
        device=torch.device("cpu"),
        dtype=torch.float64,
        start_sigma=start_sigma,
    )
    assert timesteps[0].item() / 1000.0 == pytest.approx(start_sigma, abs=1e-6)
    assert deltas.sum().item() == pytest.approx(-start_sigma, abs=1e-6)


def test_truncated_flow_integration_reaches_clean_endpoint_for_exact_velocity() -> None:
    scheduler = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=5.0)
    clean = torch.tensor([[-0.3, 0.8]], dtype=torch.float32)
    noise = torch.tensor([[1.2, -0.7]], dtype=torch.float32)
    start_sigma = 0.25
    sample = (1.0 - start_sigma) * clean + start_sigma * noise
    velocity = noise - clean
    _, deltas = scheduler.build_inference_schedule(
        num_inference_steps=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
        start_sigma=start_sigma,
    )
    for delta in deltas:
        sample = scheduler.step(velocity, delta, sample)
    torch.testing.assert_close(sample, clean)


def test_zero_filled_prior_aligns_previous_tail() -> None:
    previous = np.arange(32 * 7, dtype=np.float32).reshape(32, 7)
    prior, overlap = build_zero_filled_action_prior(previous, executed_actions=10, action_horizon=32)
    assert overlap == 22
    torch.testing.assert_close(prior[:22], torch.from_numpy(previous[10:]))
    torch.testing.assert_close(prior[22:], torch.zeros((10, 7)))


def test_schedule_rejects_invalid_start_sigma() -> None:
    scheduler = WanContinuousFlowMatchScheduler()
    with pytest.raises(ValueError, match="start_sigma"):
        scheduler.build_inference_schedule(4, torch.device("cpu"), torch.float32, start_sigma=1.1)


def test_default_schedule_matches_released_formula_at_every_audited_nfe() -> None:
    scheduler = WanContinuousFlowMatchScheduler(shift=5.0)
    for nfe in range(1, 11):
        for dtype in (torch.float32, torch.bfloat16):
            time, delta = scheduler.build_inference_schedule(nfe, torch.device("cpu"), dtype)
            u = torch.linspace(1.0, 0.0, nfe + 1, dtype=torch.float32)
            sigma = 5.0 * u / (1.0 + 4.0 * u)
            assert torch.equal(time, (sigma[:-1] * 1000.0).to(dtype))
            assert torch.equal(delta, (sigma[1:] - sigma[:-1]).to(dtype))


def test_oracle_uses_baseline_noise_and_preserves_the_control_tensor() -> None:
    from types import SimpleNamespace

    class RecordingModel:
        def __init__(self):
            self.calls = []

        def infer_action(self, **kwargs):
            self.calls.append(kwargs)
            return {"action": kwargs["initial_noise"].clone()}

    model = RecordingModel()
    baseline = torch.ones((32, 7))
    noise = torch.randn((32, 7), generator=torch.Generator().manual_seed(42))
    previous = torch.arange(32 * 7).reshape(32, 7).float()
    result = run_oracle_grid(
        model=model,
        infer_kwargs={"num_inference_steps": 10, "seed": 42},
        baseline_action=baseline,
        baseline_sampling={"initial_noise": noise},
        previous_replan={"baseline": {"normalized_action": previous.tolist()}, "num_actions_executed": 10},
        cfg=SimpleNamespace(AUDIT={"cold_nfe": [2, 4, 6, 10], "warm_nfe": [2, 4, 6, 10], "warm_sigmas": [0.0, 0.75, 1.0]}),
    )
    assert len(model.calls) == 7  # three reduced cold schedules and four partial-flow warm schedules
    assert all(torch.equal(call["initial_noise"], noise) for call in model.calls)
    assert all(call["seed"] is None for call in model.calls)
    assert torch.equal(baseline, torch.ones_like(baseline))
    assert result["cold"][-1]["normalized_action"] == baseline.tolist()
    for sample in result["warm"]:
        if sample["start_sigma"] == 0:
            assert sample["actual_nfe"] == 0
            assert sample["normalized_action"][:22] == previous[10:].tolist()
            assert np.count_nonzero(sample["normalized_action"][22:]) == 0


def test_b_plot_excludes_unpaired_first_chunks() -> None:
    rows = [
        {"episode": "task/ep0", "control_chunk_index": chunk,
         "kind": kind, "start_sigma": sigma, "requested_nfe": nfe}
        for kind, sigma, chunks in (("cold", 1.0, (0, 1)), ("warm", 0.75, (1,)))
        for chunk in chunks for nfe in (2, 4)
    ]
    paired, count = _paired_warm_rows(rows)
    assert count == 1
    assert len(paired) == 4
    assert {row["control_chunk_index"] for row in paired} == {1}


def test_trajectory_selection_includes_every_task() -> None:
    labels = [f"{suite}/task0/ep{episode}" for suite in ("a", "b", "c", "d") for episode in range(3)]
    selected = _representative_episodes(labels)
    assert len(selected) == 8
    assert all(sum(label.startswith(suite) for label in selected) == 2 for suite in ("a", "b", "c", "d"))


def test_analysis_pipeline_smoke(tmp_path: Path) -> None:
    episode_dir = tmp_path / "input" / "adaptive_refinement_audit" / "episodes"
    episode_dir.mkdir(parents=True)
    horizon, action_dim = 6, 7
    replans = []
    for chunk in range(3):
        baseline = np.full((horizon, action_dim), 0.02 * chunk, dtype=np.float32)
        cold = []
        for nfe, error in ((1, 0.12), (2, 0.08), (4, 0.03), (6, 0.01), (10, 0.0)):
            cold.append(
                {
                    "nfe": nfe,
                    "actual_nfe": nfe,
                    "normalized_action": (baseline + error).tolist(),
                }
            )
        warm = []
        for sigma in (0.0, 0.5, 1.0):
            for nfe, error in ((2, 0.04), (4, 0.01), (6, 0.005), (10, 0.0)):
                warm.append(
                    {
                        "start_sigma": sigma,
                        "requested_nfe": nfe,
                        "actual_nfe": 0 if sigma == 0 else nfe,
                        "normalized_action": (baseline + error).tolist(),
                    }
                )
        replans.append(
            {
                "control_chunk_index": chunk,
                "env_step": chunk * 2,
                "baseline": {"normalized_action": baseline.tolist()},
                "num_actions_executed": 2,
                "terminated_after_chunk": chunk == 2,
                "oracle": {
                    "same_initial_noise": True,
                    "cold": cold,
                    "warm": warm,
                    "warm_prior": {"overlap": 4},
                },
            }
        )
        payload = {
            "schema_version": 1,
            "official_source_commit": "synthetic-test",
            "suite_name": "libero_spatial",
            "task_id": 0,
            "episode_id": 0,
            "success": True,
            "action_horizon": horizon,
            "action_dim": action_dim,
            "configured_replan_steps": 2,
            "n_max": 10,
            "replans": replans,
        }
    (episode_dir / "episode.json").write_text(json.dumps(payload), encoding="utf-8")
    output = tmp_path / "analysis"
    summary = analyze(
        Namespace(
            input=tmp_path / "input",
            output=output,
            tolerance=0.05,
            selected_nfe=4,
            selected_warm_sigma=0.5,
        )
    )
    assert summary["valid_transitions"] == 2
    assert (output / "REPORT.md").is_file()
    assert (output / "B2_warm_grid_heatmap.png").is_file()
