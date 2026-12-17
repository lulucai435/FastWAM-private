from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/libero"))

import analyze_first_step_scalar_audit as scalar_analysis
from analyze_first_step_scalar_audit import analyze, compute_scores, score_catalog
from extract_first_step_scalar_audit import FirstStepCapture, reconstruct_first_clean_action
from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler


class _DummyMoT:
    @staticmethod
    def _apply_expert_post_block_tensor(**kwargs):
        return kwargs["residual_x"]


class _DummyModel:
    def __init__(self):
        self.mot = _DummyMoT()
        self.action_expert = SimpleNamespace(blocks=[object() for _ in range(30)])

    def _denoise_action_with_video_cache_and_pooled_features(self, latents_action, **_kwargs):
        hidden = latents_action
        all_hidden = []
        for index, block in enumerate(self.action_expert.blocks):
            hidden = self.mot._apply_expert_post_block_tensor(
                block=block, residual_x=hidden + float(index + 1),
                mixed_attn_out=torch.empty(0), gate_msa=torch.empty(0),
                shift_mlp=torch.empty(0), scale_mlp=torch.empty(0),
                gate_mlp=torch.empty(0), context=torch.empty(0),
                context_mask=torch.empty(0),
            )
            all_hidden.append(hidden)
        return hidden[..., :7], all_hidden


def test_capture_builds_fullgraph_compiled_audit_callable(monkeypatch):
    compiled_calls = []

    def fake_compile(fn, **kwargs):
        compiled_calls.append(kwargs)
        return fn

    monkeypatch.setattr(torch, "compile", fake_compile)
    model = _DummyModel()
    capture = FirstStepCapture(model)
    assert capture.compiled_denoise.__self__ is capture
    assert compiled_calls == [{"mode": "reduce-overhead", "fullgraph": True}]


def test_capture_collects_only_compact_outputs_from_one_existing_forward():
    capture = FirstStepCapture.__new__(FirstStepCapture)
    capture.layers = (0, 7, 14, 22, 29)
    capture.last = None
    capture.calls = 0
    latent = torch.arange(32 * 8, dtype=torch.float32).reshape(1, 32, 8)
    velocity = latent[..., :7]
    all_pooled = [latent.float().mean(dim=1) + index for index in range(30)]
    selected_hidden = [latent + index for index in range(5)]
    capture.compiled_denoise = lambda **_kwargs: (
        velocity, all_pooled, selected_hidden,
    )
    returned_velocity, returned_pooled = capture(latents_action=latent)
    assert capture.calls == 1
    assert returned_velocity is velocity and returned_pooled is all_pooled
    assert capture.last["hidden_pooled"].shape == (5, 8)
    assert capture.last["velocity_stats"].shape == (4, 7)
    assert capture.last["hidden_rms"].shape == (5,)
    assert capture.last["hidden_token_dispersion"].shape == (5,)
    torch.testing.assert_close(
        capture.last["hidden_pooled"][1], all_pooled[7][0]
    )
    assert capture.last["hidden_rms"][0] > 0
    assert capture.last["hidden_token_dispersion"][0] > 0


def test_clean_reconstruction_uses_released_flow_convention():
    scheduler = WanContinuousFlowMatchScheduler()
    clean = torch.tensor([[[-0.4, 0.2], [0.8, -0.3]]])
    noise = torch.tensor([[[0.6, -0.7], [0.1, 0.9]]])
    velocity = scheduler.training_target(clean, noise, torch.tensor(1000.0))
    recovered = reconstruct_first_clean_action(scheduler, noise, velocity, sigma=1.0)
    torch.testing.assert_close(recovered, clean)


def test_predeclared_catalog_is_small_fixed_and_unlearned():
    catalog = score_catalog()
    assert len(catalog) == 24
    assert len({row["score"] for row in catalog}) == 24
    assert all(row["predeclared"] for row in catalog)
    assert {row["family"] for row in catalog} == {
        "velocity", "clean_action", "hidden", "depth_change",
    }


def test_score_definitions_include_arm_gripper_and_depth():
    velocity = np.arange(32 * 7, dtype=np.float32).reshape(32, 7) / 100
    clean = np.linspace(-1, 1, 32 * 7, dtype=np.float32).reshape(32, 7)
    pooled = np.stack([np.arange(8, dtype=np.float32) + index for index in range(5)])
    arrays = dict(
        first_velocity=velocity, first_clean_action=clean, hidden_pooled=pooled,
        hidden_rms=np.arange(5, dtype=np.float32) + 1,
        hidden_token_dispersion=np.arange(5, dtype=np.float32) / 10,
    )
    scores = compute_scores(arrays)
    assert set(scores) == {row["score"] for row in score_catalog()}
    assert scores["velocity_mae"] == pytest.approx(np.abs(velocity).mean())
    assert scores["clean_first_diff_rms_gripper"] == pytest.approx(
        np.sqrt(np.mean(np.diff(clean[:, -1]) ** 2))
    )
    assert scores["depth_cosine_distance_sum"] >= 0
    assert scores["depth_relative_l2_sum"] >= 0


def test_end_to_end_analysis_emits_required_tables_and_plots(tmp_path, monkeypatch):
    feature_root, output = tmp_path / "features", tmp_path / "analysis"
    (feature_root / "metadata").mkdir(parents=True)
    (feature_root / "states").mkdir()
    monkeypatch.setattr(scalar_analysis, "BOOTSTRAP_DRAWS", 100)
    for index in range(295):
        suite_index = (index // 72) % 4
        suite = ("libero_10", "libero_goal", "libero_object", "libero_spatial")[suite_index]
        task = (index // 24) % 3
        state_id = f"state_{index:03d}"
        value = 1.0 + index / 295
        velocity = np.linspace(0, value, 32 * 7, dtype=np.float32).reshape(32, 7)
        clean = np.sin(np.linspace(0, value * 4, 32 * 7)).astype(np.float32).reshape(32, 7)
        feature_path = feature_root / "states" / f"{state_id}.npz"
        np.savez_compressed(
            feature_path, first_velocity=velocity, first_clean_action=clean,
            hidden_pooled=np.stack([
                np.linspace(0.1, value + layer, 1024, dtype=np.float32)
                for layer in range(5)
            ]),
            hidden_rms=np.asarray([value + layer for layer in range(5)], dtype=np.float32),
            hidden_token_dispersion=np.asarray(
                [value / (layer + 1) for layer in range(5)], dtype=np.float32
            ),
        )
        labels = {"0.005": 2 + (index % 9), "0.01": 2 + ((index + 2) % 9),
                  "0.02": 2 + ((index + 4) % 9)}
        (feature_root / "metadata" / f"{state_id}.json").write_text(
            __import__("json").dumps(dict(
                state_id=state_id, suite_name=suite, task_id=task,
                episode_id=index // 8, control_chunk_index=index % 8,
                labels=labels, feature_file=str(feature_path),
            ))
        )
    result = analyze(feature_root, output)
    assert result["states"] == 295 and result["tasks"] == 12
    assert result["predeclared_scores"] == 24
    assert sum(1 for _ in __import__("csv").DictReader(
        (output / "top_per_task_correlations.csv").open()
    )) == 5 * 12
    for name in (
        "primary_ranking.csv", "scalar_sensitivity.csv",
        "top_per_task_correlations.csv", "top_suite_correlations.csv",
        "difficulty_bin_distributions.csv", "auroc.csv", "REPORT.md",
        "top_scores_vs_nstar.png", "top_score_difficulty_bins.png",
        "tolerance_sensitivity.png", "summary.json",
    ):
        assert (output / name).stat().st_size > 0
