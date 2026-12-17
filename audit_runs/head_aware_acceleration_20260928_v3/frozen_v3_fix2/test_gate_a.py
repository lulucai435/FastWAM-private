from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import torch

from gate_a import call_policy, percentile, replay_observation, selected_states


def test_fixed_twelve_middle_episode_zero_states():
    _, states = selected_states()
    assert len(states) == 12
    assert len({tuple(s["key"][:2]) for s in states}) == 12
    assert all(s["key"][2] == 0 and s["phase"] == "discovery" for s in states)
    assert len({s["key"][0] for s in states}) == 4


def test_replay_observation_uses_saved_rgb_and_axis_angle():
    raw = np.array([.1, .2, .3, .2, -.1, .4, .5, -.5], dtype=np.float32)
    image = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    data = {"raw_proprio": raw, "image_image": image,
            "image_wrist_image": image + 1}
    obs = replay_observation(data)
    assert np.array_equal(obs["agentview_image"], image[::-1, ::-1])
    assert np.array_equal(obs["robot0_eef_pos"], raw[:3])
    assert np.array_equal(obs["robot0_gripper_qpos"], raw[6:])
    assert abs(np.linalg.norm(obs["robot0_eef_quat"]) - 1) < 1e-12


def test_policy_adapter_injects_exact_noise_and_restores_method():
    class FakeModel:
        def infer_action(self, *, initial_noise=None, compile_action_infer=True):
            assert initial_noise is noise
            assert compile_action_infer is True
            return {"action": torch.zeros(32, 7)}

    class FakeEvaluator:
        @staticmethod
        def _predict_action_chunk(*, model, **_kwargs):
            assert "compile_action_infer" in inspect.signature(model.infer_action).parameters
            result = model.infer_action(compile_action_infer=True)
            return np.zeros((32, 7)), {}, None, {"result": result}

    noise = torch.arange(32 * 7, dtype=torch.float32).reshape(32, 7)
    model = FakeModel()
    original = model.infer_action
    cfg = SimpleNamespace(data=SimpleNamespace(train=SimpleNamespace(video_size=[224, 448])))
    state = {"instruction": "test"}
    executed, normalized = call_policy(FakeEvaluator(), model, object(), cfg, state, {}, noise)
    assert np.array_equal(executed, np.zeros((32, 7)))
    assert np.array_equal(normalized, np.zeros((32, 7)))
    assert model.infer_action == original


def test_summary_median_and_p90():
    result = percentile([1, 2, 3, 4])
    assert result["n"] == 4 and result["median"] == 2.5
    assert abs(result["p90"] - 3.7) < 1e-12
