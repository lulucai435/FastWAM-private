from __future__ import annotations

import sys
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/libero"))

from experiments.libero.build_future_prior_residuals import residual_metrics
from experiments.libero.analyze_future_prior import (
    analyze_arrays, ranking_metrics, derangement, demean, histogram_mi,
    mutual_information_baseline, mismatched_controls,
)


def test_all_residual_metrics_and_shape_validation():
    z = np.asarray([3.0, 4.0])
    assert residual_metrics(z, z) == pytest.approx({"R_l2": 0, "R_cos": 0, "R_rel": 0})
    error = residual_metrics(2 * z, z)
    assert error["R_l2"] == pytest.approx(5 / np.sqrt(2))
    assert error["R_cos"] == pytest.approx(0)
    assert error["R_rel"] == pytest.approx(5 / (5 + 1e-8))
    with pytest.raises(ValueError, match="shapes"):
        residual_metrics(z, z[:, None])
    with pytest.raises(ValueError, match="Nonfinite"):
        residual_metrics(z, [np.nan, 1])


def test_reliable_score_is_negative_residual_and_ties_are_grouped():
    perfect = ranking_metrics([0, 1, 2, 3], [0.01, 0.09, 0.1, 0.2])
    assert perfect["auroc_reliable"] == perfect["auprc_average_precision_reliable"] == 1
    tied = ranking_metrics([1, 1, 1, 1], [0.01, 0.09, 0.1, 0.2])
    assert tied["auroc_reliable"] == tied["auprc_average_precision_reliable"] == 0.5
    assert ranking_metrics([0, 1, 2], [0, 0, 0])["auroc_reliable"] is None


def test_derangement_is_bijective_without_self_pairs_and_preserves_task():
    groups = np.array(["a"] * 7 + ["b"] * 3)
    mapping = derangement(groups, np.random.default_rng(2))
    assert np.all(mapping != np.arange(10)) and len(np.unique(mapping)) == 10
    np.testing.assert_array_equal(groups[mapping], groups)
    with pytest.raises(ValueError, match="at least two"):
        derangement(["a", "b", "b"], np.random.default_rng(2))


def test_mi_independent_balanced_grid_and_identical_binary_variables():
    x = np.repeat([0, 1], 50)
    y = np.tile(np.repeat([0, 1], 25), 2)
    assert histogram_mi(x, y) == pytest.approx(0)
    assert histogram_mi(x, x) == pytest.approx(np.log(2))
    result = mutual_information_baseline(x, x, np.zeros(100), permutations=12)
    assert result["mi_nats"] > result["global_shuffle_q95"]
    assert result == mutual_information_baseline(x, x, np.zeros(100), permutations=12)


def test_seed_means_are_not_pseudoreplicated_and_task_demeaning_is_raw():
    error = np.linspace(0, 0.2, 30)
    tasks = np.repeat(["a", "b", "c"], 10)
    values = np.stack([error, 2 * error, 3 * error], axis=1)
    by_seed = np.stack([values + seed * 0.002 for seed in range(4)], axis=1)
    result = analyze_arrays(by_seed.mean(axis=1), by_seed, error, error / 2, values + 0.01, tasks, permutations=3)
    assert result["transitions"] == 30 and result["M"] == 4
    assert set(result["metrics"]) == {"R_l2", "R_cos", "R_rel"}
    for signal in result["metrics"].values():
        assert signal["spearman"] == pytest.approx(1)
        assert signal["auroc_reliable"] == 1
        assert len(signal["seed_stability"]["pairwise_seed_spearman"]) == 6
        assert all(v == pytest.approx(1) for v in signal["seed_stability"]["seed_vs_mean_spearman"].values())
    centered = demean([1, 3, 10, 14], np.asarray(["a", "a", "b", "b"]))
    np.testing.assert_array_equal(centered, [-1, 1, -2, 2])


def test_mismatched_future_control_recomputes_actual_latent_distances():
    realized = np.arange(1, 9, dtype=float).reshape(4, 2)
    predicted = np.stack([realized] * 4, axis=1)
    result = mismatched_controls(predicted, realized, np.asarray([0.01, 0.11, 0.03, 0.12]),
                                 np.asarray(["a", "a", "b", "b"]), permutations=2)
    for control in result.values():
        assert control["all_pairs_i_ne_j"] and len(control["runs"]) == 2
        assert all(i != j for i, j in enumerate(control["first_mapping"]))
        assert set(control["runs"][0]) == {"R_l2", "R_cos", "R_rel"}


def test_verified_artifact_pipeline_recomputes_labels_and_rejects_tampering(tmp_path, monkeypatch):
    """Synthetic files exercise collection->GT/table->analysis, not model performance."""
    import torch
    from test_future_prior_collection import config
    from experiments.libero import build_future_prior_residuals as build
    from experiments.libero.future_prior_collection import file_sha256
    from experiments.libero.future_prior_probe import fixed_probe_noise
    from experiments.libero.analyze_future_prior import load_verified_residuals, main

    episode_dir = tmp_path / "collection/future_prior_e16/synthetic/task00/episode000"
    episode_dir.mkdir(parents=True)
    plans = []
    shape = build.LATENT_SHAPE
    for index in range(5):
        normalized = np.full((32, 7), index ** 2 / 25, dtype=np.float32)
        offsets = [0, 4, 8, 12, 16] if index < 4 else [0]
        executed = 16 if index < 4 else 1
        arrays = {"normalized_action": normalized, "execution_action": normalized,
                  "initial_noise": build.expected_action_inputs()[0], "initial_flow_state": build.expected_action_inputs()[0],
                  "timesteps": build.expected_action_inputs()[1], "deltas": build.expected_action_inputs()[2],
                  "raw_proprio": np.zeros(8, np.float32), "normalized_proprio": np.zeros((1, 8), np.float32),
                  "observation_latent": np.full(shape, index, np.float32),
                  "executed_actions": normalized[:executed], "frame_offsets": np.asarray(offsets)}
        for cam in ("image", "wrist_image"):
            arrays[f"frames_{cam}"] = np.stack([np.full((256, 256, 3), index * 16 + step, np.uint8) for step in offsets])
        for seed in range(4):
            noise = fixed_probe_noise(shape, seed).to(torch.bfloat16).float().numpy()
            velocity = np.full(shape, index / 10, np.float32)
            arrays.update({f"probe_noise_seed{seed}": noise, f"velocity_seed{seed}": velocity,
                           f"prediction_seed{seed}": noise - velocity})
        path = episode_dir / f"plan{index:04d}.npz"
        np.savez_compressed(path, **arrays)
        plans.append({"index": index, "has_next_replan": index < 4, "action_nfe": 10, "start_sigma": 1,
                      "env_step": 30 + index * 16, "num_actions_executed": executed,
                      "file": path.name, "sha256": file_sha256(path),
                      "probe": {"rng_unchanged": True, "seeds": [
                          {"seed": seed, "sigma": 1.0, "timestep": 1000.0, "native_slot": 1,
                           "video_nfe": 1, "action_nfe": 0, "observation_prefills": 0,
                           "layer_shapes": [{"layer": layer, "query_tokens": 98, "key_tokens": 196}
                                            for layer in range(30)]} for seed in range(4)], "measured_calls": {
                          "video_queries": [98] * 120, "video_heads": [98] * 4,
                          "action_queries": [], "text_embedding": []}}})
    payload = {"complete": True, "schema": "future-prior-e16-v1", "suite": "synthetic", "task": 0, "episode": 0,
               "seed": 42, "instruction": "synthetic fixture, not a LIBERO result", "initial_state": [0.0],
               "H": 32, "E": 16, "K": 4, "full_overlap": 16, "action_nfe": 10,
               "probe_seeds": [0, 1, 2, 3], "frame_offsets": [0, 4, 8, 12, 16],
               "transitions": 4, "plans": plans, "success": False}
    (episode_dir / "episode.json").write_text(json.dumps(payload))
    calls = []

    def synthetic_gt(model, frames, processor, cfg):
        calls.append(frames["image"][:, 0, 0, 0].tolist())
        return torch.full(shape, float(frames["image"][-1, 0, 0, 0]) / 255)

    monkeypatch.setattr(build, "encode_realized_future", synthetic_gt)
    output = tmp_path / "residuals"
    manifest = build.collect_residuals(tmp_path / "collection", output, model=None, processor=None,
                                       cfg=config(), expected_episodes={("synthetic", 0, 0)})
    assert manifest["transitions"] == 4 and manifest["rows"] == 16
    assert manifest["plans"] == 5 and manifest["collected_video_probe_nfe"] == 20
    assert manifest["censored_terminal_plans"] == 1
    assert len(calls) == 4 and calls[0] == [0, 4, 8, 12, 16]
    loaded = load_verified_residuals(output)
    assert loaded[2].shape == (4, 4, 3)
    np.testing.assert_allclose(loaded[3], [0.04, 0.12, 0.20, 0.28], atol=1e-7)
    with pytest.raises(ValueError, match="coverage"):
        build.collect_residuals(tmp_path / "collection", tmp_path / "wrong", model=None, processor=None,
                                cfg=config(), expected_episodes={("synthetic", 0, 1)})
    monkeypatch.setattr(sys, "argv", ["analyze_future_prior", "--residuals", str(output), "--output", str(tmp_path / "analysis")])
    main()
    assert (tmp_path / "analysis/REPORT.md").is_file()
    assert len(list((tmp_path / "analysis").glob("*.png"))) == 3
    assert json.loads((tmp_path / "analysis/summary.json").read_text())["transitions"] == 4
    from experiments.libero.run_future_prior_pipeline import verify_pipeline_outputs
    pool = tmp_path / "collection/.worker_pool"
    pool.mkdir()
    (pool / "failed_tasks.txt").write_text("")
    (pool / "pending_tasks.txt").write_text("")
    completion = verify_pipeline_outputs(tmp_path, [("synthetic", 0)], 1)
    assert completion["pipeline_outputs_verified"] and completion["transitions"] == 4
    assert not completion["scientific_conclusion_reviewed"]
    (pool / "pending_tasks.txt").write_text("synthetic,0\n")
    with pytest.raises(ValueError, match="Worker pool"):
        verify_pipeline_outputs(tmp_path, [("synthetic", 0)], 1)
    # A completion marker alone is not sufficient: subsequent tampering fails.
    (output / "transitions_by_seed.csv").write_text("corrupt\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_verified_residuals(output)
    # Reject semantically wrong sampler inputs even when the file's checksum is
    # recomputed: this catches a collector/configuration bug, not just corruption.
    path = episode_dir / plans[0]["file"]
    with np.load(path, allow_pickle=False) as stored:
        changed = {key: stored[key].copy() for key in stored.files}
    changed["timesteps"][0] = 500.0
    np.savez_compressed(path, **changed)
    altered_record = dict(plans[0], sha256=file_sha256(path))
    with pytest.raises(ValueError, match="proper-N10"):
        build.read_verified_plan(episode_dir, altered_record)
