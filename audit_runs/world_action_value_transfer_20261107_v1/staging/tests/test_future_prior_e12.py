from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "experiments/libero")]
from test_future_prior_probe import tiny_model
from test_future_prior_collection import config, images, planned_context
from experiments.libero.future_prior_collection import FuturePriorEpisodeRecorder, validate_collection_config
from experiments.libero.future_prior_e12 import realized_rgb, decode_prefix, frozen_frame_features, temporal_distances
from experiments.libero.analyze_future_prior_e12 import pairwise_temporal_rmse, mismatch_controls
from experiments.libero.audit_future_prior_inputs import tail_errors


def test_e12_is_explicit_opt_in_and_e16_default_stays_strict():
    cfg = config()
    validate_collection_config(cfg, 32)
    cfg.EVALUATION.replan_steps = 12
    with pytest.raises(ValueError):
        validate_collection_config(cfg, 32)
    cfg.FUTURE_PRIOR.protocol = "e12_partial_rgb"
    validate_collection_config(cfg, 32)
    for e in (10, 16):
        cfg.EVALUATION.replan_steps = e
        with pytest.raises(ValueError):
            validate_collection_config(cfg, 32)


def test_e12_collector_exact_frames_prefix_and_terminal(tmp_path, tiny_model):
    model, kwargs, calls = tiny_model
    rec = FuturePriorEpisodeRecorder(output_root=tmp_path, suite="synthetic", task=0, episode=0,
        instruction="unit", initial_state=[1.25], seed=42, source_commit="test", checkpoint="test", execution_steps=12)
    for index, count in ((0, 12), (1, 5)):
        context = planned_context(model, kwargs, index * 12)
        action = context["normalized_action"].numpy()
        original = action.copy()
        rec.begin_replan(env_step=30 + 12 * index, audit_context=context, execution_action=action, model=model)
        np.testing.assert_array_equal(action, original)
        for step in range(count):
            rec.add_executed_action(action[step], images(index * 12 + step + 1))
    rec.finalize(success=False, termination_reason="max_steps")
    payload = json.loads((rec.root / "episode.json").read_text())
    assert payload["schema"] == "future-prior-e12-v1"
    assert payload["E"] == 12 and payload["full_overlap"] == 20
    assert payload["frame_offsets"] == [0, 4, 8, 12]
    assert payload["transitions"] == 1 and not payload["success"]
    assert len(calls) == 2  # only normal planning VAE calls
    with np.load(rec.root / "plan0000.npz") as data:
        np.testing.assert_array_equal(data["frames_image"][:, 0, 0, 0], [0, 4, 8, 12])
        np.testing.assert_array_equal(data["executed_actions"], data["execution_action"][:12])
        assert len(data["frames_image"]) == 4
    with np.load(rec.root / "plan0001.npz") as data:
        np.testing.assert_array_equal(data["frame_offsets"], [0, 4])
    for plan in payload["plans"]:
        assert plan["probe"]["rng_unchanged"]
        assert plan["probe"]["measured_calls"]["action_queries"] == []


@pytest.mark.parametrize("kind", ["extra_action", "endpoint", "time", "changed_action"])
def test_e12_rejects_invalid_execution(tmp_path, tiny_model, kind):
    model, kwargs, _ = tiny_model
    rec = FuturePriorEpisodeRecorder(output_root=tmp_path, suite="synthetic", task=0, episode=0,
        instruction="unit", initial_state=[0], seed=42, source_commit="test", checkpoint="test", execution_steps=12)
    context = planned_context(model, kwargs, 0)
    action = context["normalized_action"].numpy()
    rec.begin_replan(env_step=30, audit_context=context, execution_action=action, model=model)
    if kind == "changed_action":
        with pytest.raises(ValueError, match="Executed action differs"):
            rec.add_executed_action(action[0] + 1, images(1))
        return
    for step in range(12):
        rec.add_executed_action(action[step], images(step + 1))
    if kind == "extra_action":
        with pytest.raises(ValueError, match="Exceeded E=12"):
            rec.add_executed_action(action[12], images(13))
    else:
        context = planned_context(model, kwargs, 13 if kind == "endpoint" else 12)
        with pytest.raises(ValueError, match="differ|exactly E=12"):
            rec.begin_replan(env_step=43 if kind == "time" else 42, audit_context=context,
                             execution_action=action, model=model)


def test_rgb_rejects_plus16_and_preserves_camera_order():
    frames = {key: np.stack([images(t)[key] for t in (0, 4, 8, 12)]) for key in ("image", "wrist_image")}
    rgb = realized_rgb(frames)
    assert rgb.shape == (4, 3, 224, 448)
    np.testing.assert_allclose(rgb[:, :, :, :224].mean(axis=(1, 2, 3), dtype=np.float64), np.array([0, 4, 8, 12]) / 255, atol=1e-7)
    np.testing.assert_allclose(rgb[:, :, :, 224:].mean(axis=(1, 2, 3), dtype=np.float64), 1 - np.array([0, 4, 8, 12]) / 255, atol=1e-7)
    bad = {key: np.concatenate((value, value[:1])) for key, value in frames.items()}
    with pytest.raises(ValueError, match="exactly four"):
        realized_rgb(bad)


def test_decode_never_exports_predicted_plus16():
    class VAE:
        def decode(self, z, device, tiled):
            assert z.shape == (1, 48, 2, 14, 28) and not tiled
            return torch.tensor([-1., -.5, 0., .5, 1.]).view(1, 1, 5, 1, 1).expand(1, 3, 5, 224, 448)
    latent = np.zeros((1, 48, 1, 14, 28), np.float32)
    decoded = decode_prefix(VAE(), latent, latent, device="cpu", dtype=torch.float32)
    assert decoded.shape == (3, 3, 224, 448)
    np.testing.assert_array_equal(decoded[:, 0, 0, 0], [.25, .5, .75])


def test_resize_white_boundary_stays_in_feature_input_range():
    white = np.full((4, 256, 256, 3), 255, np.uint8)
    black = np.zeros_like(white)
    rgb = realized_rgb({"image": white, "wrist_image": black})
    assert rgb.min() == 0 and rgb.max() == 1
    np.testing.assert_allclose(rgb[:, :, :, :224], 1, atol=1e-7)
    assert np.all(rgb[:, :, :, 224:] == 0)


def test_features_are_identical_single_frame_paths_for_both_sides():
    calls = []
    def encode(x, scale):
        assert x.shape == (1, 3, 1, 224, 448)  # no temporal clip or +16 access
        calls.append(x.clone())
        return x.mean().expand(1, 48, 1, 14, 28)
    vae = SimpleNamespace(model=SimpleNamespace(encode=encode), scale="same")
    rgb = np.stack([np.full((3, 224, 448), v, np.float32) for v in (.2, .4, .8)])
    pred = frozen_frame_features(vae, rgb, device="cpu", dtype=torch.float32)
    gt = frozen_frame_features(vae, rgb.copy(), device="cpu", dtype=torch.float32)
    np.testing.assert_array_equal(pred, gt)
    assert len(calls) == 6
    for a, b in zip(calls[:3], calls[3:]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@torch.no_grad()
def test_actual_causal_decoder_chunk_indexing_and_reset():
    from fastwam.models.wan22.wan_video_vae import VideoVAE38_
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20)
            vae = VideoVAE38_(dim=8, z_dim=4, dec_dim=8, num_res_blocks=1).eval()
            z = torch.randn(1, 4, 2, 2, 2)
        scale = [torch.zeros(4), torch.ones(4)]
        chunks = []
        def hook(module, args, kwargs, output):
            chunks.append((bool(kwargs.get("first_chunk", False)), output[0].shape[2]))
        handle = vae.decoder.register_forward_hook(hook, with_kwargs=True)
        decoded = vae.decode(z, scale)
        handle.remove()
        assert chunks == [(True, 1), (False, 4)]
        assert decoded.shape == (1, 3, 5, 32, 32)
        current = vae.decode(z[:, :, :1], scale)
        altered = z.clone()
        altered[:, :, 1:] += 1
        changed = vae.decode(altered, scale)
        torch.testing.assert_close(decoded[:, :, :1], current, rtol=0, atol=0)
        torch.testing.assert_close(decoded[:, :, :1], changed[:, :, :1], rtol=0, atol=0)
        assert not torch.equal(decoded[:, :, 1:4], changed[:, :, 1:4])
        torch.testing.assert_close(decoded, vae.decode(z, scale), rtol=0, atol=0)
    finally:
        torch.set_num_threads(threads)


def test_e12_action_labels_and_scalar_temporal_aggregation():
    old, new = np.zeros((32, 7)), np.zeros((32, 7))
    old[12:16] = 1
    old[16:32] = 2
    k4, full = tail_errors(old, new, 12)
    assert k4 == 1
    assert full == pytest.approx(np.sqrt((4 + 16 * 4) / 20))
    values = temporal_distances(np.array([[1.], [2.], [3.]]), np.zeros((3, 1)))
    np.testing.assert_array_equal(values, [1, 2, 3, 2])
    assert values[-1] != pytest.approx(np.sqrt(14 / 3))
    with pytest.raises(ValueError):
        temporal_distances(np.zeros((4, 2)), np.zeros((4, 2)))


def test_pairwise_controls_recompute_distances_and_keep_source_labels():
    rng = np.random.default_rng(12)
    gt = rng.normal(size=(6, 3, 5)).astype(np.float32)
    pred = rng.normal(size=(6, 4, 3, 5)).astype(np.float32)
    pairwise = pairwise_temporal_rmse(pred, gt, block_size=2)
    for i in range(6):
        for seed in range(4):
            for j in range(6):
                np.testing.assert_allclose(pairwise[i, seed, j], temporal_distances(pred[i, seed], gt[j]), atol=1e-12)
    errors, tasks = np.array([.01, .2, .03, .4, .05, .6]), np.array(["a"] * 3 + ["b"] * 3)
    controls = mismatch_controls(pairwise, errors, tasks, permutations=2)
    from experiments.libero.analyze_future_prior import ranking_metrics
    for scope, result in controls.items():
        for run in result["runs"]:
            mapping = np.array(run["mapping"])
            assert np.all(mapping != np.arange(6)) and len(set(mapping)) == 6
            if scope == "within_task":
                np.testing.assert_array_equal(tasks, tasks[mapping])
            values = np.stack([np.mean([temporal_distances(pred[i, s], gt[j]) for s in range(4)], axis=0)
                               for i, j in enumerate(mapping)])
            assert run["metrics"]["R12"]["auroc_reliable"] == ranking_metrics(values[:, 2], errors)["auroc_reliable"]
    with pytest.raises(ValueError):
        pairwise_temporal_rmse(pred[:, :, :2], gt[:, :2])


def test_e12_manager_changes_only_E_and_instrumentation_protocol(tmp_path):
    from experiments.libero.run_future_prior_pipeline import manager_command as original
    from experiments.libero.run_future_prior_e12_pipeline import manager_command
    for phase in ("pilot", "full"):
        old = original(ROOT, tmp_path / "assets", tmp_path / "output", phase)
        new = manager_command(ROOT, tmp_path / "assets", tmp_path / "output", phase)
        assert new[-1] == "FUTURE_PRIOR.protocol=e12_partial_rgb"
        new = new[:-1]
        new[new.index("EVALUATION.replan_steps=12")] = "EVALUATION.replan_steps=16"
        assert old == new


@pytest.mark.parametrize("kind", ["invalid_phase", "missing_pilot", "existing_output"])
def test_e12_shell_rejects_unsafe_launch(tmp_path, kind):
    import subprocess
    output = tmp_path / "output"
    if kind == "existing_output":
        output.mkdir()
    command = ["bash", str(ROOT / "scripts/run_future_prior_e12_pipeline.sh"), "absent_source", "absent_assets",
               "absent_smoke", "absent_e16_source", str(output),
               "bad" if kind == "invalid_phase" else ("full" if kind == "missing_pilot" else "pilot")]
    result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    assert result.returncode == 2 and "Traceback" not in result.stderr


def test_e12_pilot_marker_alone_is_not_evidence(tmp_path):
    from experiments.libero.run_future_prior_e12_pipeline import verify_pilot
    (tmp_path / "PILOT_COMPLETE.json").write_text(json.dumps({"phase": "pilot", "source_sha256": "test",
        "pipeline_outputs_verified": True, "episodes": 1}))
    with pytest.raises(FileNotFoundError):
        verify_pilot(tmp_path, "test")
    with pytest.raises(ValueError):
        verify_pilot(tmp_path, "other")
