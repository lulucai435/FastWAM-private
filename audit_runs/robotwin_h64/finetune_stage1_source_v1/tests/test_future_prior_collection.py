from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/libero"))

from test_future_prior_probe import tiny_model
from experiments.libero.future_prior_collection import (
    FuturePriorEpisodeRecorder, training_video_tensor, encode_realized_future,
    validate_collection_config, FRAME_OFFSETS, file_sha256,
)


def config():
    return OmegaConf.create({
        "seed": 42,
        "EVALUATION": {"replan_steps": 16, "num_inference_steps": 10,
                       "num_steps_wait": 30, "binarize_gripper": True,
                       "compile_action_infer": True, "sigma_shift": 5.0},
        "data": {"train": {"num_frames": 33, "global_sample_stride": 1, "action_video_freq_ratio": 4,
                           "concat_multi_camera": "horizontal", "video_size": [224, 448]}},
        "FUTURE_PRIOR": {"enabled": True, "probe_seeds": [0, 1, 2, 3]},
    })


def images(step):
    return {"image": np.full((256, 256, 3), step, dtype=np.uint8),
            "wrist_image": np.full((256, 256, 3), 255 - step, dtype=np.uint8)}


def make_recorder(root):
    return FuturePriorEpisodeRecorder(output_root=root, suite="synthetic", task=0, episode=0,
                                      instruction="unit test only", initial_state=[0.1234567890123],
                                      seed=42, source_commit="test", checkpoint="test")


def planned_context(model, kwargs, step):
    planned = model.infer_action(**kwargs, return_video_probe_cache=True)
    return {"normalized_action": planned["action"], "sampling": planned["sampling"],
            "raw_images": images(step), "raw_proprio": np.zeros(8, np.float32),
            "normalized_proprio": torch.zeros(1, 8), "video_probe_cache": planned["video_probe_cache"]}


def test_collection_preserves_prefix_and_saves_exact_cadence_and_terminal_censoring(tmp_path, tiny_model):
    model, kwargs, vae_calls = tiny_model
    rec = make_recorder(tmp_path)
    for index, count in ((0, 16), (1, 7)):
        context = planned_context(model, kwargs, index * 16)
        action = context["normalized_action"].numpy()
        original = action.copy()
        rec.begin_replan(env_step=30 + 16 * index, audit_context=context,
                         execution_action=action, model=model)
        np.testing.assert_array_equal(action, original)
        for step in range(count):
            raw = images(index * 16 + step + 1)
            rec.add_executed_action(action[step].tolist(), raw)
            raw["image"].fill(123)  # saved frames must own storage
    rec.finalize(success=True, termination_reason="success")
    assert len(vae_calls) == 2  # Only the two normal planning calls
    payload = json.loads((rec.root / "episode.json").read_text())
    assert payload["initial_state"] == [0.1234567890123]
    assert payload["complete"] and payload["transitions"] == 1
    assert [p["has_next_replan"] for p in payload["plans"]] == [True, False]
    for plan in payload["plans"]:
        assert file_sha256(rec.root / plan["file"]) == plan["sha256"]
        assert plan["probe"]["measured_calls"]["action_queries"] == []
        assert len(plan["probe"]["measured_calls"]["video_heads"]) == 4
    with np.load(rec.root / "plan0000.npz") as data:
        np.testing.assert_array_equal(data["frame_offsets"], FRAME_OFFSETS)
        np.testing.assert_array_equal(data["frames_image"][:, 0, 0, 0], FRAME_OFFSETS)
        assert data["frames_image"].dtype == np.uint8
        np.testing.assert_array_equal(data["executed_actions"], data["execution_action"][:16])
        for seed in range(4):
            np.testing.assert_array_equal(data[f"prediction_seed{seed}"],
                                          data[f"probe_noise_seed{seed}"] - data[f"velocity_seed{seed}"])
    with np.load(rec.root / "plan0001.npz") as data:
        np.testing.assert_array_equal(data["frame_offsets"], [0, 4])
        assert len(data["executed_actions"]) == 7
    with pytest.raises(FileExistsError):
        make_recorder(tmp_path)


@pytest.mark.parametrize("kind", ["execution", "endpoint", "time"])
def test_bad_execution_or_next_state_is_rejected(tmp_path, tiny_model, kind):
    model, kwargs, _ = tiny_model
    rec = make_recorder(tmp_path)
    context = planned_context(model, kwargs, 0)
    action = context["normalized_action"].numpy()
    rec.begin_replan(env_step=30, audit_context=context, execution_action=action, model=model)
    if kind == "execution":
        with pytest.raises(ValueError, match="Executed action differs"):
            rec.add_executed_action(action[0] + 1, images(1))
    else:
        for step in range(16):
            rec.add_executed_action(action[step], images(step + 1))
        next_context = planned_context(model, kwargs, 17 if kind == "endpoint" else 16)
        with pytest.raises(ValueError, match="differ|exactly E=16"):
            rec.begin_replan(env_step=47 if kind == "time" else 46,
                             audit_context=next_context, execution_action=action, model=model)
    assert not json.loads((rec.root / "episode.json").read_text())["complete"]


@pytest.mark.parametrize("key,value", [("EVALUATION.replan_steps", 10),
                                       ("EVALUATION.num_inference_steps", 4),
                                       ("EVALUATION.compile_action_infer", False),
                                       ("EVALUATION.sigma_shift", 0),
                                       ("ORACLE_DYNAMIC_N.enabled", True),
                                       ("EVALUATION.visualize_future_video", True)])
def test_collection_rejects_protocol_changes(key, value):
    cfg = config()
    validate_collection_config(cfg, 32)
    OmegaConf.update(cfg, key, value, force_add=True)
    with pytest.raises(ValueError):
        validate_collection_config(cfg, 32)


def test_training_preprocessing_matches_actual_dataset_get_and_vae_slot_selection():
    from torchvision.transforms import Resize
    from fastwam.datasets.lerobot.transforms.image import ToTensor
    from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
    from fastwam.datasets.dataset_utils import ResizeSmallestSideAspectPreserving, CenterCrop, Normalize

    rng = np.random.default_rng(77)
    frames = {key: rng.integers(0, 256, (5, 256, 256, 3), dtype=np.uint8)
              for key in ("image", "wrist_image")}
    processor = SimpleNamespace(shape_meta={"images": [
        {"key": key, "shape": [3, 224, 224]} for key in ("image", "wrist_image")]},
        num_output_cameras=2, train_transforms=[ToTensor(), Resize([224, 224])])
    actual = training_video_tensor(frames, processor, config())
    pixel_values = torch.stack([
        Resize([224, 224])(ToTensor()(torch.from_numpy(frames[key]).permute(0, 3, 1, 2)))
        for key in ("image", "wrist_image")])
    sample = {"pixel_values": pixel_values, "image_is_pad": torch.zeros(5, dtype=torch.bool),
              "action_is_pad": torch.zeros(16, dtype=torch.bool),
              "proprio_is_pad": torch.zeros(17, dtype=torch.bool), "action": torch.zeros(16, 7),
              "proprio": torch.zeros(17, 8), "instruction": "test"}

    class Samples:
        presample_images = True
        def __getitem__(self, index):
            return sample

    dataset = RobotVideoDataset.__new__(RobotVideoDataset)
    dataset.lerobot_dataset = Samples()
    dataset.max_padding_retry = 0
    dataset.skip_padding_as_possible = False
    dataset.concat_multi_camera = "horizontal"
    dataset.override_instruction = None
    dataset.use_text_embed_cache = False
    size = {"img_h": 224, "img_w": 448}
    dataset.resize_transform = ResizeSmallestSideAspectPreserving(size)
    dataset.crop_transform = CenterCrop(size)
    dataset.normalize_transform = Normalize({"mean": 0.5, "std": 0.5})
    torch.testing.assert_close(actual, dataset._get(0)["video"].unsqueeze(0), rtol=0, atol=0)
    calls = []
    scale = object()

    def encode(video, received_scale):
        calls.append(tuple(video.shape))
        assert received_scale is scale
        torch.testing.assert_close(video, actual, rtol=0, atol=0)
        return torch.tensor([0.0, 7.0]).reshape(1, 1, 2, 1, 1)

    model = SimpleNamespace(device="cpu", torch_dtype=torch.float32,
                            vae=SimpleNamespace(model=SimpleNamespace(encode=encode), scale=scale))
    gt = encode_realized_future(model, frames, processor, config())
    assert calls == [(1, 3, 5, 224, 448)] and gt.item() == 7
    with pytest.raises(ValueError, match="five lossless"):
        training_video_tensor({k: v[:1] for k, v in frames.items()}, processor, config())


@pytest.mark.parametrize("execution_steps", [12, 16])
def test_actual_episode_loop_has_identical_actions_with_collection_toggle(tmp_path, tiny_model, execution_steps):
    """Execute the actual loop AST; only simulator/image adapter/progress UI are stubs."""
    import ast
    import os
    from experiments.libero.future_prior_collection import future_prior_enabled

    source = ROOT / "experiments/libero/eval_libero_single.py"
    node = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "run_single_episode")
    ast_source = "from __future__ import annotations\n" + ast.unparse(node)
    model, kwargs, _ = tiny_model

    class Progress:
        def __init__(self, **kwargs): pass
        def update(self, n): pass
        def close(self): pass

    class Environment:
        def reset(self): self.step_number, self.actions = 0, []
        def set_init_state(self, state): return {"step": 0}
        def step(self, action):
            self.actions.append(action)
            self.step_number += 1
            return {"step": self.step_number}, 0, self.step_number == 53, {}

    def predict(**arguments):
        cfg = arguments["cfg"]
        context = planned_context(model, kwargs, arguments["obs"]["step"])
        return context["normalized_action"].numpy(), context["raw_images"], None, context

    namespace = {"_get_max_steps": lambda _: 400, "_get_future_frame_capture_steps": lambda _: FRAME_OFFSETS,
                 "future_prior_enabled": future_prior_enabled, "validate_collection_config": validate_collection_config,
                 "FuturePriorEpisodeRecorder": FuturePriorEpisodeRecorder,
                 "audit_enabled": lambda _: False, "oracle_dynamic_n_enabled": lambda _: False,
                 "adaptive_integration_enabled": lambda _: False, "Path": Path, "os": os,
                 "_source_commit": lambda: "test", "tqdm": Progress, "_predict_action_chunk": predict,
                 "get_libero_dummy_action": lambda: [0] * 7, "get_libero_image": lambda obs: images(obs["step"]),
                 "np": np}
    exec(compile(ast_source, str(source), "exec"), namespace)
    executed = []
    for enabled in (False, True):
        cfg = config()
        cfg.EVALUATION.replan_steps = execution_steps
        if execution_steps == 12:
            cfg.FUTURE_PRIOR.protocol = "e12_partial_rgb"
        cfg.FUTURE_PRIOR.enabled = enabled
        cfg.EVALUATION.update(task_suite_name="synthetic", task_id=0, output_dir=str(tmp_path))
        cfg.ckpt = "synthetic-test"
        env = Environment()
        success, replay, _, _ = namespace["run_single_episode"](
            env, [0], "test", model, None, cfg, 0,
            action_horizon=32, input_w=448, input_h=224, model_device="cpu")
        assert success and len(replay) == 23
        executed.append(env.actions)
    np.testing.assert_array_equal(executed[0], executed[1])
    record = json.loads((tmp_path / f"future_prior_e{execution_steps}/synthetic/task00/episode000/episode.json").read_text())
    assert record["transitions"] == 1
    assert [p["num_actions_executed"] for p in record["plans"]] == [execution_steps, 23 - execution_steps]
