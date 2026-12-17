"""Real tiny DiT/MoT CPU tests; these are not released-model GPU results."""
import io

import pytest
import torch

from test_future_prior_probe import tiny_model  # noqa: F401
from future_prior_probe import fixed_probe_noise


def test_joint_is_one_prefill_and_action_only_gets_current(tiny_model, monkeypatch):
    model, kwargs, _ = tiny_model
    base = model.infer_action(**kwargs, return_video_probe_cache=True)
    traces = {"prefill": [], "action": []}
    prefill = model.mot.prefill_video_cache_tensor
    denoise = model._denoise_action_with_video_cache

    def traced_prefill(**inputs):
        traces["prefill"].append(inputs)
        return prefill(**inputs)

    def traced_action(**inputs):
        traces["action"].append((inputs["video_cache_k"], inputs["action_attention_mask"]))
        return denoise(**inputs)

    monkeypatch.setattr(model.mot, "prefill_video_cache_tensor", traced_prefill)
    monkeypatch.setattr(model, "_denoise_action_with_video_cache", traced_action)
    rng = torch.get_rng_state().clone()
    joint = model.infer_action(**kwargs, return_video_probe_cache=True,
                              future_video_noise=fixed_probe_noise((1, 4, 2, 4, 4), 71))
    assert torch.equal(rng, torch.get_rng_state())
    assert len(traces["prefill"]) == 1
    inputs = traces["prefill"][0]
    assert inputs["video_tokens"].shape == (1, 12, 24)
    mask = inputs["video_attention_mask"]
    assert mask[:4, :4].all() and not mask[:4, 4:].any() and mask[4:].all()
    assert len(traces["action"]) == 10
    for keys, mask in traces["action"]:
        assert all(k.shape == (1, 4, 24) for k in keys)
        assert mask.shape == (32, 36) and mask.all()
    for name in ("video_k", "video_v"):
        for a, b in zip(base["video_probe_cache"][name], joint["video_probe_cache"][name]):
            torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(base["action"], joint["action"], rtol=2e-5, atol=2e-6)
    assert joint["video_probe_cache"]["video_context_mask"].shape == (1, 4, 4)
    assert joint["future_video_cache"]["timestep"] == 1000
    assert [x["native_slot"] for x in joint["future_video_cache"]["slots"]] == [1, 2]


def test_temporal_positions_timesteps_noise_isolation_and_serialization(tiny_model, monkeypatch):
    model, kwargs, _ = tiny_model
    prepared = []
    prepare = model.video_expert.prepare

    def traced(**inputs):
        output = prepare(**inputs)
        prepared.append((inputs, output))
        return output

    monkeypatch.setattr(model.video_expert, "prepare", traced)
    noise = fixed_probe_noise((1, 4, 2, 4, 4), 71)
    joint = model.infer_action(**kwargs, return_video_probe_cache=True, future_video_noise=noise)
    inputs, output = prepared[0]
    assert inputs["x"].shape == (1, 4, 3, 4, 4)
    assert inputs["timestep"].item() == 1000
    current_inputs = dict(inputs, x=inputs["x"][:, :, :1], timestep=torch.zeros(1))
    current = prepare(**current_inputs)
    torch.testing.assert_close(output[2][:, :4], current[2], rtol=0, atol=0)
    assert not torch.equal(output[2][:, :4], output[2][:, 4:8])
    torch.testing.assert_close(output[5], model.video_expert.get_freqs(3, 2, 2))
    buffer = io.BytesIO()
    torch.save(joint["future_video_cache"], buffer)
    buffer.seek(0)
    restored = torch.load(buffer, weights_only=True)
    for slot in range(2):
        changed = noise.clone()
        changed[:, :, slot] += 4
        other = model.infer_action(**kwargs, return_video_probe_cache=True, future_video_noise=changed)
        torch.testing.assert_close(joint["action"], other["action"], rtol=2e-5, atol=2e-6)
        for name in ("video_k", "video_v"):
            for a, b in zip(joint["video_probe_cache"][name], other["video_probe_cache"][name]):
                torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
        assert not torch.equal(joint["future_video_cache"]["slots"][slot]["video_k"][0],
                               other["future_video_cache"]["slots"][slot]["video_k"][0])
    for a, b in zip(restored["slots"], joint["future_video_cache"]["slots"]):
        for name in ("video_k", "video_v"):
            for x, y in zip(a[name], b[name]):
                torch.testing.assert_close(x, y, rtol=0, atol=0)


@pytest.mark.parametrize("extra,match", [
    ({"action_horizon": 16}, "action_horizon"),
    ({"future_video_noise": torch.zeros(1, 4, 1, 4, 4)}, "shape"),
    ({"future_video_noise": torch.full((1, 4, 2, 4, 4), float("nan"))}, "finite"),
    ({"video_feature_layers": (0,)}, "pooled"),
])
def test_reject_invalid_joint_inputs(tiny_model, extra, match):
    model, kwargs, _ = tiny_model
    inputs = dict(kwargs, future_video_noise=torch.zeros(1, 4, 2, 4, 4))
    inputs.update(extra)
    with pytest.raises(ValueError, match=match):
        model.infer_action(**inputs)


def test_audit_logic_on_real_tiny_modules(tiny_model):
    from audit_one_pass_future_kv import audit_state
    model, kwargs, _ = tiny_model
    result, tensors, prepared = audit_state(model, kwargs, compiled=False)
    assert result["passed"], result
    assert len(result["seeds"]) == 2
    assert prepared[0]["video_tokens"].shape[1] == 4
    assert prepared[1]["video_tokens"].shape[1] == 12
    assert len(tensors["future"]["slots"]) == 2


def test_audit_detects_current_to_future_mask_leak(tiny_model, monkeypatch):
    from audit_one_pass_future_kv import audit_state
    model, kwargs, _ = tiny_model
    original = model.video_expert.build_video_to_video_mask

    def leaky(**inputs):
        return torch.ones_like(original(**inputs))

    monkeypatch.setattr(model.video_expert, "build_video_to_video_mask", leaky)
    result, _, _ = audit_state(model, kwargs, compiled=False)
    assert not result["passed"]
    assert any(not row["checks"]["current_kv_invariance"] for row in result["seeds"])
