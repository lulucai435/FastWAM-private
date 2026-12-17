"""Synthetic end-to-end artifact tests, not released-model performance evidence."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "experiments/libero")]
from test_future_prior_collection import config, images
from experiments.libero.future_prior_collection import file_sha256, write_json
from experiments.libero.build_future_prior_residuals import expected_action_inputs
from experiments.libero.future_prior_probe import fixed_probe_noise
from experiments.libero import build_future_prior_e12_residuals as builder
from experiments.libero import analyze_future_prior_e12 as analysis


@pytest.fixture
def synthetic_collection(tmp_path):
    root = tmp_path / "collection/future_prior_e12/libero_10/task00/episode000"
    root.mkdir(parents=True)
    noise, times, deltas = expected_action_inputs()
    plans = []
    latent_shape = (1, 48, 1, 14, 28)
    for index, count in enumerate((12, 12, 12, 2)):
        offsets = [n for n in (0, 4, 8, 12) if n <= count]
        action = np.full((32, 7), [0, .05, .25, .3][index], np.float32)
        arrays = {"normalized_action": action, "execution_action": action, "executed_actions": action[:count],
                  "initial_noise": noise, "initial_flow_state": noise, "timesteps": times, "deltas": deltas,
                  "raw_proprio": np.zeros(8, np.float32), "normalized_proprio": np.zeros((1, 8), np.float32),
                  "observation_latent": np.full(latent_shape, index / 10, np.float32),
                  "frame_offsets": np.array(offsets)}
        for cam in ("image", "wrist_image"):
            arrays[f"frames_{cam}"] = np.stack([images(12 * index + offset)[cam] for offset in offsets])
        for seed in range(4):
            epsilon = fixed_probe_noise(latent_shape, seed).to(torch.bfloat16).float().numpy()
            velocity = np.full(latent_shape, index / 10, np.float32)
            arrays.update({f"probe_noise_seed{seed}": epsilon, f"velocity_seed{seed}": velocity,
                           f"prediction_seed{seed}": epsilon - velocity})
        path = root / f"plan{index:04d}.npz"
        np.savez_compressed(path, **arrays)
        trace = {"sigma": 1.0, "timestep": 1000.0, "native_slot": 1, "video_nfe": 1,
                 "action_nfe": 0, "observation_prefills": 0,
                 "layer_shapes": [{"layer": layer, "query_tokens": 98, "key_tokens": 196} for layer in range(30)]}
        plans.append({"index": index, "env_step": 30 + 12 * index, "num_actions_executed": count,
                      "has_next_replan": index < 3, "action_nfe": 10, "start_sigma": 1.0,
                      "file": path.name, "sha256": file_sha256(path),
                      "probe": {"rng_unchanged": True, "seeds": [{"seed": seed, **trace} for seed in range(4)],
                          "measured_calls": {"video_queries": [98] * 120, "video_heads": [98] * 4,
                                             "action_queries": [], "text_embedding": []}}})
    write_json(root / "episode.json", {"schema": "future-prior-e12-v1", "complete": True,
        "suite": "libero_10", "task": 0, "episode": 0, "H": 32, "E": 12, "K": 4,
        "full_overlap": 20, "action_nfe": 10, "seed": 42, "frame_offsets": [0, 4, 8, 12],
        "probe_seeds": [0, 1, 2, 3], "instruction": "synthetic fixture", "initial_state": [0],
        "plans": plans, "transitions": 3, "success": False, "termination_reason": "max_steps"})
    return tmp_path / "collection", root


@pytest.fixture
def synthetic_residuals(tmp_path, synthetic_collection, monkeypatch):
    collection, _ = synthetic_collection
    cfg = config()
    cfg.EVALUATION.replan_steps = 12
    cfg.FUTURE_PRIOR.protocol = "e12_partial_rgb"
    # Explicit stubs isolate artifact plumbing. Actual decoder indexing is tested
    # with the real tiny architecture elsewhere and must pass on GPU before use.
    def indexing(*args, **kwargs):
        return {"passed": True, "primary_indices": [1, 2, 3], "primary_offsets": [4, 8, 12],
                "realized_future_frames_used": 0, "synthetic_fixture": True}
    def decode(vae, observation, prediction, **kwargs):
        value = float(np.clip(prediction.mean() + .5, 0, 1))
        return np.full((3, 3, 224, 448), value, np.float32)
    def features(vae, rgb, **kwargs):
        return np.stack([np.full((48, 14, 28), frame[:, :, :224].mean(dtype=np.float64), np.float32) for frame in rgb])
    monkeypatch.setattr(builder, "verify_decoder_indexing", indexing)
    monkeypatch.setattr(builder, "decode_prefix", decode)
    monkeypatch.setattr(builder, "frozen_frame_features", features)
    output = tmp_path / "residuals"
    manifest = builder.collect_residuals(collection, output, vae=None, cfg=cfg,
                                         expected_episodes={("libero_10", 0, 0)}, device="cpu", dtype=torch.float32)
    return output, manifest


def test_synthetic_artifacts_include_failed_episode_all_seeds_and_causal_labels(synthetic_residuals):
    output, manifest = synthetic_residuals
    assert manifest["episodes"] == 1 and manifest["successes"] == 0
    assert manifest["transitions"] == 3 and manifest["rows"] == 12
    assert manifest["vae_single_frame_feature_encode_calls"] == 48
    assert manifest["normal_action_dit_nfe"] == 40 and manifest["extra_video_dit_nfe"] == 16
    assert manifest["realized_offsets"] == [0, 4, 8, 12]
    verified, seeds, drift, arrays = analysis.load_verified(output)
    assert verified == manifest
    for rep in ("rgb", "vae"):
        assert seeds[rep].shape == (3, 4, 4) and drift[rep].shape == (3, 4)
        assert arrays[rep]["predictions"].shape[:3] == (3, 4, 3)
    np.testing.assert_allclose([row["action_tail_rmse_K4"] for row in manifest["transition_files"]], [.05, .2, .05], atol=1e-7)


def test_synthetic_end_to_end_analysis(tmp_path, synthetic_residuals):
    output, _ = synthetic_residuals
    summary = analysis.analyze(output, tmp_path / "analysis")
    assert summary["success_rate"] == 0 and summary["reliable_fraction"] == pytest.approx(2 / 3)
    assert len(summary["plots"]) == 12
    for rep in ("rgb", "vae"):
        data = summary["representations"][rep]
        assert set(data["metrics"]) == {"R4", "R8", "R12", "R4_12"}
        for scope in ("global", "within_task"):
            assert len(data["wrong_future_pairing"][scope]["runs"]) == 32
    marker = json.loads((tmp_path / "analysis/ANALYSIS_COMPLETE.json").read_text())
    assert not marker["experiment_C0_complete"] and not marker["scientific_conclusion_reviewed"]
    for name, digest in marker["artifacts"].items():
        assert file_sha256(tmp_path / "analysis" / name) == digest


def test_changed_source_is_not_accepted(synthetic_residuals, synthetic_collection):
    output, _ = synthetic_residuals
    _, root = synthetic_collection
    (root / "episode.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed raw source"):
        analysis.load_verified(output)


def test_builder_rejects_E16_frames_even_with_updated_plan_hash(tmp_path, synthetic_collection):
    from experiments.libero.build_future_prior_residuals import read_verified_plan
    _, root = synthetic_collection
    payload = json.loads((root / "episode.json").read_text())
    record = payload["plans"][0]
    path = root / record["file"]
    with np.load(path) as data:
        arrays = {key: data[key].copy() for key in data.files}
    arrays["frame_offsets"] = np.array([0, 4, 8, 12, 16])
    np.savez_compressed(path, **arrays)
    record["sha256"] = file_sha256(path)
    with pytest.raises(ValueError, match="frame cadence"):
        read_verified_plan(root, record, execution_steps=12)
