from __future__ import annotations

import json
import sys
from pathlib import Path
from types import MethodType

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/libero"))

from fastwam.models.wan22.action_dit import ActionDiT
from fastwam.models.wan22.fastwam import FastWAM
from fastwam.models.wan22.mot import MoT
from fastwam.models.wan22.wan_video_dit import WanVideoDiT
from future_prior_probe import (
    PROBE_SEEDS, fixed_probe_noise, probe_native_future_slot, require_native_replan_alignment,
)


@pytest.fixture
def tiny_model():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(173)
        common = dict(ffn_dim=48, text_dim=8, freq_dim=8, eps=1e-6,
                      num_heads=2, attn_head_dim=12, num_layers=2)
        video = WanVideoDiT(hidden_dim=24, in_dim=4, out_dim=4, patch_size=(1, 2, 2),
                            has_image_input=False, seperated_timestep=True,
                            video_attention_mask_mode="first_frame_causal", **common)
        action = ActionDiT(hidden_dim=16, action_dim=7, **common)
        mot = MoT({"video": video, "action": action})
        model = FastWAM(video, action, mot, nn.Identity(), text_dim=8, proprio_dim=3)
        observation = torch.randn(1, 4, 1, 4, 4)
        context = torch.randn(1, 3, 8)
        proprio = torch.randn(1, 3)
    vae_calls = []

    def encode(self, input_image, **kwargs):
        vae_calls.append(tuple(input_image.shape))
        return observation.clone()

    # The actual DiT/MoT/action modules run; only the pretrained VAE is replaced
    # with a fixed latent. These are CPU structural/numerical tests, not LIBERO.
    model._encode_input_image_latents_tensor = MethodType(encode, model)
    kwargs = dict(prompt=None, input_image=torch.zeros(1, 3, 16, 16),
                  action_horizon=32, context=context, proprio=proprio,
                  context_mask=torch.tensor([[True, True, False]]), seed=42,
                  num_inference_steps=10, return_sampling_metadata=True)
    yield model, kwargs, vae_calls
    torch.set_num_threads(threads)


def capture_cache(model, kwargs):
    return model.infer_action(**kwargs, return_video_probe_cache=True)["video_probe_cache"]


def test_cache_export_does_not_change_full_action(tiny_model):
    model, kwargs, vae_calls = tiny_model
    ordinary = model.infer_action(**kwargs)
    exported = model.infer_action(**kwargs, return_video_probe_cache=True)
    assert "video_probe_cache" not in ordinary
    torch.testing.assert_close(ordinary["action"], exported["action"], rtol=0, atol=0)
    assert ordinary["sampling"]["actual_nfe"] == exported["sampling"]["actual_nfe"] == 10
    assert len(vae_calls) == 2  # once per complete action inference, not twice for export
    cache = exported["video_probe_cache"]
    assert cache["context"].shape == (1, 4, 8)  # prompt + SAME appended proprio token
    for before, after in zip(cache["video_k"], capture_cache(model, kwargs)["video_k"]):
        assert before.data_ptr() != after.data_ptr()
        torch.testing.assert_close(before, after, rtol=0, atol=0)


@pytest.mark.parametrize("seed", PROBE_SEEDS)
def test_cached_future_matches_real_two_slot_video_forward(tiny_model, seed, record_property):
    model, kwargs, _ = tiny_model
    cache = capture_cache(model, kwargs)
    noise = fixed_probe_noise(tuple(cache["first_frame_latents"].shape), seed)
    cached = probe_native_future_slot(model, cache, noise)
    reference = model.video_expert(
        x=torch.cat([cache["first_frame_latents"], noise], dim=2),
        timestep=torch.tensor([1000.0]), context=cache["context"], context_mask=cache["context_mask"],
        fuse_vae_embedding_in_latents=True,
    )[:, :, 1:2]
    torch.testing.assert_close(cached["velocity"], reference, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(cached["prediction"], noise - reference, rtol=2e-5, atol=2e-6)
    record_property("seed", seed)
    record_property("velocity_max_abs_diff", float((cached["velocity"] - reference).abs().max().detach()))
    assert cached["trace"]["native_slot"] == 1
    assert cached["trace"]["timestep"] == 1000


def test_measured_probe_calls_are_future_only_and_preserve_cache_rng_and_actions(
    tiny_model, monkeypatch, record_property
):
    model, kwargs, vae_calls = tiny_model
    planned = model.infer_action(**kwargs, return_video_probe_cache=True)
    cache = planned["video_probe_cache"]
    saved_kv = [v.clone() for v in cache["video_k"] + cache["video_v"]]
    rng = torch.get_rng_state().clone()
    calls = {"video_queries": [], "action_queries": [], "video_heads": [], "text_embedding": []}
    handles = []
    for block in model.video_expert.blocks:
        handles.append(block.self_attn.q.register_forward_hook(
            lambda m, args, out: calls["video_queries"].append(args[0].shape[1])))
    for block in model.action_expert.blocks:
        handles.append(block.self_attn.q.register_forward_hook(
            lambda m, args, out: calls["action_queries"].append(args[0].shape[1])))
    handles.append(model.video_expert.head.register_forward_hook(
        lambda m, args, out: calls["video_heads"].append(args[0].shape[1])))
    handles.append(model.video_expert.text_embedding.register_forward_hook(
        lambda m, args, out: calls["text_embedding"].append(args[0].shape[1])))

    def no_prefill(*args, **kwargs):
        pytest.fail("Probe must not recompute observation prefill")

    with monkeypatch.context() as patch:
        patch.setattr(model.mot, "prefill_video_cache_tensor", no_prefill)
        for seed in PROBE_SEEDS:
            result = probe_native_future_slot(
                model, cache, fixed_probe_noise(tuple(cache["first_frame_latents"].shape), seed))
            assert result["trace"]["layer_shapes"] == [
                {"layer": 0, "query_tokens": 4, "key_tokens": 8},
                {"layer": 1, "query_tokens": 4, "key_tokens": 8},
            ]
    for handle in handles:
        handle.remove()
    assert calls == {"video_queries": [4] * 8, "action_queries": [],
                     "video_heads": [4] * 4, "text_embedding": []}
    record_property("measured_calls_for_four_seeds", json.dumps(calls))
    assert len(vae_calls) == 1
    assert torch.equal(torch.get_rng_state(), rng)
    for before, after in zip(saved_kv, cache["video_k"] + cache["video_v"]):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    replay = model.infer_action(**kwargs)
    torch.testing.assert_close(planned["action"], replay["action"], rtol=0, atol=0)


def test_fixed_noise_is_identical_across_states_and_does_not_touch_global_rng():
    before = torch.get_rng_state().clone()
    for seed in PROBE_SEEDS:
        torch.testing.assert_close(fixed_probe_noise((1, 4, 1, 4, 4), seed),
                                   fixed_probe_noise((1, 4, 1, 4, 4), seed), rtol=0, atol=0)
    assert torch.equal(before, torch.get_rng_state())
    assert not torch.equal(fixed_probe_noise((1, 4, 1, 4, 4), 0),
                           fixed_probe_noise((1, 4, 1, 4, 4), 1))


def test_misaligned_e10_is_rejected_before_residual_pairing():
    with pytest.raises(ValueError, match="not E=10"):
        require_native_replan_alignment(10)
    require_native_replan_alignment(16)


def test_future_noise_shape_and_incomplete_cache_are_rejected(tiny_model):
    model, kwargs, _ = tiny_model
    cache = capture_cache(model, kwargs)
    with pytest.raises(ValueError, match="Noise must match"):
        probe_native_future_slot(model, cache, torch.zeros(1, 4, 2, 4, 4))
    invalid = dict(cache, video_k=cache["video_k"][:-1])
    with pytest.raises(ValueError, match="every Video-DiT layer"):
        probe_native_future_slot(model, invalid, torch.zeros_like(cache["first_frame_latents"]))


def test_gpu_validation_logic_runs_against_real_tiny_cpu_modules(tiny_model):
    from validate_future_prior_probe import validate_mode

    model, kwargs, _ = tiny_model
    baseline = model.infer_action(**kwargs)["action"]
    report, arrays = validate_mode(model, kwargs, baseline, compiled=False)
    assert report["passed"], report["checks"]
    assert all(report["checks"].values())
    assert len(report["seeds"]) == 4
    assert len(arrays) == 16


def test_v2_requires_same_mode_reference_without_loosening_tolerance(tiny_model):
    from validate_future_prior_probe import validate_mode

    model, kwargs, _ = tiny_model
    baseline = model.infer_action(**kwargs)["action"]
    # An eager comparison to a different-mode log is diagnostic only when an
    # independent eager reference exists; old v1 behavior remains unchanged.
    legacy, _ = validate_mode(model, kwargs, baseline + 0.02, compiled=False)
    assert not legacy["passed"] and not legacy["checks"]["logged_action_reproduced"]
    matched, _ = validate_mode(model, kwargs, baseline + 0.02, compiled=False, same_mode_reference=baseline)
    assert matched["passed"] and matched["same_mode_reference_error"]["rmse"] == 0
    assert not matched["diagnostic_checks"]["eager_vs_original_compiled_log"]
    bad_reference, _ = validate_mode(model, kwargs, baseline, compiled=False, same_mode_reference=baseline + 0.02)
    assert not bad_reference["passed"]
    assert not bad_reference["checks"]["unmodified_same_mode_action_reproduced"]
