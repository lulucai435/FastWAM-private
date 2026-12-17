from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/libero"))
from audit_future_prior_inputs import check_observation, native_slots, tail_errors


def test_native_slots_do_not_have_e10_endpoint():
    slots = native_slots(33, 4, 4)
    assert [s["endpoint"] for s in slots] == [0, 16, 32]
    assert slots[1]["new_frame_offsets"] == [4, 8, 12, 16]
    assert slots[2]["new_frame_offsets"] == [20, 24, 28, 32]
    assert not any(s["endpoint"] == 10 for s in slots)


@pytest.mark.parametrize("args", [(33, 0, 4), (32, 4, 4), (33, 4, 3)])
def test_incomplete_native_group_is_rejected(args):
    with pytest.raises(ValueError):
        native_slots(*args)


def test_tail_error_uses_executed_offset_and_normalized_units():
    previous = np.arange(32 * 7, dtype=np.float32).reshape(32, 7) / 100
    current = np.zeros_like(previous)
    current[:22] = previous[10:]
    assert tail_errors(previous, current, 10) == (0.0, 0.0)
    current[:4] += 0.2
    k4, full = tail_errors(previous, current, 10)
    assert k4 == pytest.approx(0.2)
    assert full == pytest.approx(0.2 * np.sqrt(4 / 22))


def test_invalid_observation_is_not_counted_as_available(tmp_path):
    path = tmp_path / "invalid.npz"
    np.savez(path, image_image=np.zeros((1, 1, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="Invalid observation"):
        check_observation(path)


@pytest.mark.parametrize("source", [ROOT, ROOT / "audit_runs/followup_20260912_v1/source"])
def test_actual_flow_parameterization_at_sigma_one(source):
    # Import the real scheduler directly, without initializing the model package.
    path = source / "src/fastwam/models/wan22/schedulers/scheduler_continuous.py"
    if source != ROOT and not path.is_file():
        pytest.skip("Optional Experiment-A frozen snapshot is not present in this checkout")
    spec = importlib.util.spec_from_file_location("audited_video_flow", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    scheduler = module.WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=5.0)
    generator = torch.Generator().manual_seed(173)
    z = torch.randn(1, 48, 1, 2, 2, generator=generator)
    noise = torch.randn(z.shape, generator=generator)
    timestep = torch.tensor([1000.0])
    x = scheduler.add_noise(z, noise, timestep)
    velocity = scheduler.training_target(z, noise, timestep)
    torch.testing.assert_close(x, noise, rtol=0, atol=0)
    torch.testing.assert_close(noise - velocity, z, rtol=1e-5, atol=1e-6)


def test_staged_state_rejects_overwrite_and_detects_changed_input(tmp_path):
    from prepare_future_probe_validation import stage, verify

    observation = tmp_path / "original.npz"
    np.savez_compressed(observation,
                        image_image=np.zeros((256, 256, 3), dtype=np.uint8),
                        image_wrist_image=np.zeros((256, 256, 3), dtype=np.uint8),
                        raw_proprio=np.zeros(8, dtype=np.float32),
                        normalized_proprio=np.zeros((1, 8), dtype=np.float32))
    episode = tmp_path / "episode.json"
    episode.write_text(json.dumps({
        "suite_name": "synthetic", "task_id": 0, "episode_id": 0, "task_description": "test",
        "action_horizon": 32, "action_dim": 7, "configured_replan_steps": 10, "seed": 42,
        "replans": [{"control_chunk_index": 0, "env_step": 30, "observation_file": observation.name,
                     "baseline": {"normalized_action": np.zeros((32, 7)).tolist(),
                                  "initial_noise": np.ones((32, 7)).tolist(), "actual_nfe": 10,
                                  "start_sigma": 1, "timesteps": [1000], "deltas": [-1]}}],
    }))
    output = tmp_path / "bundle"
    manifest = stage(episode, 0, output)
    assert verify(output) == manifest
    with pytest.raises(FileExistsError):
        stage(episode, 0, output)
    (output / "state.json").write_text("{}")
    with pytest.raises(ValueError, match="Input hash mismatch"):
        verify(output)
