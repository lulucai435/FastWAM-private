from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "libero"))

from oracle_dynamic_n_audit import OracleEpisodeRecorder, run_proper_n_sweep
from analyze_oracle_dynamic_n_audit import analyze
from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler


class RecordingModel:
    def __init__(self, schedule_dtype=torch.float32):
        self.calls = []
        self.scheduler = WanContinuousFlowMatchScheduler(shift=5.0)
        self.schedule_dtype = schedule_dtype

    def infer_action(self, **kwargs):
        self.calls.append(kwargs)
        nfe = int(kwargs["num_inference_steps"])
        action = torch.full((6, 7), 0.001 * (10 - nfe), dtype=torch.float32)
        timesteps, deltas = self.scheduler.build_inference_schedule(
            nfe, torch.device("cpu"), self.schedule_dtype
        )
        return {
            "action": action,
            "sampling": {
                "initial_noise": kwargs["initial_noise"],
                "initial_flow_state": kwargs["initial_noise"],
                "start_sigma": 1.0,
                "requested_nfe": nfe,
                "actual_nfe": nfe,
                "timesteps": timesteps,
                "deltas": deltas,
            },
        }


def _reference(noise):
    scheduler = WanContinuousFlowMatchScheduler(shift=5.0)
    timesteps, deltas = scheduler.build_inference_schedule(10, torch.device("cpu"), torch.float32)
    return {
        "initial_noise": noise,
        "initial_flow_state": noise,
        "start_sigma": 1.0,
        "requested_nfe": 10,
        "actual_nfe": 10,
        "timesteps": timesteps,
        "deltas": deltas,
    }


def test_sweep_uses_same_noise_and_independent_proper_schedules() -> None:
    noise = torch.randn((6, 7), generator=torch.Generator().manual_seed(4))
    model = RecordingModel()
    selected, sweep = run_proper_n_sweep(
        model=model,
        infer_kwargs={"num_inference_steps": 10, "seed": 42},
        reference_action=torch.zeros((6, 7)),
        reference_sampling=_reference(noise),
        oracle_delta=0.0045,
        executed_prefix=3,
    )
    assert sweep["selected_n"] == 6
    assert len(sweep["candidates"]) == 10
    assert len(model.calls) == 9
    assert all(torch.equal(call["initial_noise"], noise) for call in model.calls)
    assert all(call["seed"] is None and call["start_sigma"] == 1.0 for call in model.calls)
    assert [len(row["sampling"]["timesteps"]) for row in sweep["candidates"]] == list(range(1, 11))
    assert all(row["sampling"]["timesteps"][0] == pytest.approx(1000.0) for row in sweep["candidates"])
    assert all(sum(row["sampling"]["deltas"]) == pytest.approx(-1.0, abs=1e-5) for row in sweep["candidates"])
    torch.testing.assert_close(selected, torch.full((6, 7), 0.004))


def test_threshold_is_strict_and_n10_always_exists() -> None:
    noise = torch.zeros((6, 7))
    _, sweep = run_proper_n_sweep(
        model=RecordingModel(),
        infer_kwargs={"num_inference_steps": 10},
        reference_action=torch.zeros((6, 7)),
        reference_sampling=_reference(noise),
        oracle_delta=0.004,
        executed_prefix=10,
    )
    assert sweep["selected_n"] == 7
    assert sweep["candidates"][-1]["full_rmse"] == 0.0
    assert sweep["candidates"][-1]["executed_prefix_rmse"] == 0.0


def test_sweep_accepts_released_bfloat16_schedule_rounding() -> None:
    noise = torch.zeros((6, 7))
    reference_sampling = _reference(noise)
    scheduler = WanContinuousFlowMatchScheduler(shift=5.0)
    timesteps, deltas = scheduler.build_inference_schedule(
        10, torch.device("cpu"), torch.bfloat16
    )
    reference_sampling.update(timesteps=timesteps, deltas=deltas)
    _, sweep = run_proper_n_sweep(
        model=RecordingModel(schedule_dtype=torch.bfloat16),
        infer_kwargs={"num_inference_steps": 10},
        reference_action=torch.zeros((6, 7)),
        reference_sampling=reference_sampling,
        oracle_delta=0.01,
        executed_prefix=3,
    )
    assert len(sweep["candidates"]) == 10


def test_episode_recorder_preserves_executed_prefix(tmp_path: Path) -> None:
    recorder = OracleEpisodeRecorder(
        output_root=tmp_path,
        mode="oracle",
        suite_name="libero_goal",
        task_id=1,
        episode_id=2,
        task_description="task",
        initial_state=np.arange(8, dtype=np.float32),
        action_horizon=6,
        action_dim=7,
        replan_steps=3,
        seed=42,
        source_commit="test",
        policy_checkpoint="checkpoint.pt",
        evaluation_settings={"num_inference_steps": 10},
        oracle_delta=0.01,
        save_observations=False,
    )
    noise = torch.zeros((6, 7))
    action = torch.zeros((6, 7))
    recorder.begin_replan(
        env_step=30,
        raw_images={"image": np.zeros((2, 2, 3), dtype=np.uint8)},
        raw_proprio=np.zeros(8, dtype=np.float32),
        normalized_proprio=torch.zeros((1, 8)),
        reference_action=action,
        reference_sampling=_reference(noise),
        selected_normalized_action=action,
        selected_execution_action=np.ones((6, 7), dtype=np.float32),
        sweep={"selected_n": 3},
    )
    for _ in range(3):
        recorder.add_executed_action(np.ones(7, dtype=np.float32))
    path = recorder.finalize(success=True, final_env_step=33, termination_reason="success")
    payload = json.loads(path.read_text())
    assert payload["success"] is True
    assert payload["replans"][0]["selected_n"] == 3
    assert payload["replans"][0]["num_actions_executed"] == 3
    assert payload["replans"][0]["executed_actions"] == payload["replans"][0]["selected_execution_action"][:3]
    assert payload["replans"][0]["episode_success"] is True
    assert payload["replans"][0]["termination_reason"] == "success"


def _write_synthetic_episode(root: Path, mode: str) -> None:
    episode_dir = root / "oracle_dynamic_n_audit" / mode / "episodes"
    episode_dir.mkdir(parents=True)
    reference = np.zeros((6, 7), dtype=np.float32)
    noise = torch.zeros((6, 7))
    reference_sampling = _reference(noise)
    execution = np.ones((6, 7), dtype=np.float32)
    sweep = None
    selected_n = 10
    if mode == "oracle":
        candidates = []
        for nfe in range(1, 11):
            error = np.float32(0.0021 * (10 - nfe))
            action = reference + error
            sampling = _reference(noise)
            timesteps, deltas = WanContinuousFlowMatchScheduler(shift=5.0).build_inference_schedule(
                nfe, torch.device("cpu"), torch.float32
            )
            sampling.update(requested_nfe=nfe, actual_nfe=nfe, timesteps=timesteps, deltas=deltas)
            candidates.append({
                "nfe": nfe, "normalized_action": action.tolist(),
                "full_rmse": _logged_rmse(action, reference),
                "executed_prefix_rmse": _logged_rmse(action[:3], reference[:3]),
                "arm_rmse": _logged_rmse(action[:, :-1], reference[:, :-1]),
                "executed_prefix_arm_rmse": _logged_rmse(action[:3, :-1], reference[:3, :-1]),
                "gripper_mae": float(np.mean(np.abs(action[:, -1] - reference[:, -1]))),
                "executed_prefix_gripper_mae": float(np.mean(np.abs(action[:3, -1] - reference[:3, -1]))),
                "sampling": {"start_sigma": 1.0, "requested_nfe": nfe, "actual_nfe": nfe,
                    "timesteps": timesteps.tolist(), "deltas": deltas.tolist()},
            })
        selected_n = 6
        sweep = {"oracle_delta": .01, "executed_prefix": 3, "selected_n": selected_n,
                 "candidates": candidates}
    payload = {
        "schema_version": 1, "mode": mode, "suite_name": "libero_goal", "task_id": 0,
        "episode_id": 0, "task_description": "task", "initial_state_hash": "same",
        "seed": 42, "source_commit": "commit", "policy_checkpoint": "checkpoint.pt",
        "evaluation_settings": {"num_inference_steps": 10}, "action_horizon": 6,
        "replan_steps": 3, "success": True,
        "replans": [{"control_chunk_index": 0, "env_step": 30,
            "reference": {"normalized_action": reference.tolist(),
                "sampling": {"start_sigma": 1.0, "requested_nfe": 10, "actual_nfe": 10,
                    "timesteps": reference_sampling["timesteps"].tolist(),
                    "deltas": reference_sampling["deltas"].tolist()}},
            "sweep": sweep, "selected_n": selected_n,
            "selected_execution_action": execution.tolist(),
            "executed_actions": execution[:3].tolist()}],
    }
    (episode_dir / "episode.json").write_text(json.dumps(payload), encoding="utf-8")


def _logged_rmse(left, right) -> float:
    difference = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    return float(np.sqrt(np.mean(difference * difference)))


def test_analysis_recomputes_raw_metrics_and_writes_all_outputs(tmp_path: Path) -> None:
    baseline, oracle, output = tmp_path / "baseline", tmp_path / "oracle", tmp_path / "analysis"
    _write_synthetic_episode(baseline, "fixed")
    _write_synthetic_episode(oracle, "oracle")
    summary = analyze(baseline, oracle, output)
    assert summary["matched_episodes"] == 1
    assert summary["nstar"]["distribution"]["6"] == 1
    assert summary["global_theoretical_nfe_reduction"] == pytest.approx(.4)
    for name in ("REPORT.md", "summary.json", "closed_loop_success.csv",
                 "per_state_error_curves.csv", "alternative_delta_summary.csv",
                 "episode_compute.csv", "oracle_n_distribution.png", "trajectory_nstar.png",
                 "aggregate_error_curve.png", "representative_state_error_curves.png"):
        assert (output / name).is_file()


def test_analysis_labels_actual_primary_delta(tmp_path: Path) -> None:
    baseline, oracle, output = tmp_path / "baseline", tmp_path / "oracle", tmp_path / "analysis"
    _write_synthetic_episode(baseline, "fixed")
    _write_synthetic_episode(oracle, "oracle")
    path = oracle / "oracle_dynamic_n_audit" / "oracle" / "episodes" / "episode.json"
    payload = json.loads(path.read_text())
    payload["replans"][0]["sweep"].update(oracle_delta=.02, selected_n=1)
    payload["replans"][0]["selected_n"] = 1
    path.write_text(json.dumps(payload))
    summary = analyze(baseline, oracle, output)
    assert summary["primary_delta"] == .02
    assert "Oracle N*, delta=.02" in summary["success"]
    report = (output / "REPORT.md").read_text()
    assert "delta=.02" in report
    assert "delta=.01 rollout only" not in report
