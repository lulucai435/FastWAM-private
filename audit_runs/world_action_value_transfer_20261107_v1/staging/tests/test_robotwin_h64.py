"""CPU structural checks; these do not establish trained RoboTwin policy quality."""
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import os
import subprocess
import sys

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from fastwam.datasets.lerobot.lerobot.lerobot_dataset import LeRobotDataset
from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
from fastwam.models.wan22.fastwam import FastWAM
from fastwam.models.wan22.action_dit import ActionDiT
from fastwam.models.wan22.mot import MoT
from fastwam.models.wan22.wan_video_dit import WanVideoDiT
from fastwam.models.wan22.wan_video_vae import VideoVAE38_
from fastwam.utils.samplers import ResumableEpochSampler
from experiments.robotwin.fastwam_policy.deploy_policy import WorldActionRobotWinPolicy
from experiments.robotwin.compare_horizons import read_episodes, compare
from test_future_prior_probe import tiny_model


def test_h64_config_changes_only_horizon():
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        h32 = compose(config_name="train", overrides=["task=robotwin_uncond_3cam_384_release_1e-4"])
        h64 = compose(config_name="train", overrides=["task=robotwin_uncond_3cam_384_h64_1e-4"])
    assert h32.model.action_scheduler.train_shift == h64.model.action_scheduler.train_shift == 5.0
    assert h32.model.action_scheduler.infer_shift == h64.model.action_scheduler.infer_shift == 5.0
    for split in ("train", "val"):
        assert h64.data[split].num_frames == 65
        assert not h64.data[split].skip_padding_as_possible
        assert h64.data[split].processor.num_obs_steps == 65
    for split in ("train", "val"):
        h64.data[split].num_frames = 33
    # Drop time-dependent output interpolation; compare all scientific settings.
    h32.output_dir = h64.output_dir = "unused"
    assert OmegaConf.to_container(h32, resolve=True) == OmegaConf.to_container(h64, resolve=True)


@pytest.mark.parametrize("nproc,microbatch,accumulation", [(8, 16, 8), (8, 4, 32), (4, 16, 16)])
def test_training_launcher_preserves_release_batch(tmp_path, nproc, microbatch, accumulation):
    # Stub only external executables; run the real wrapper through all validation
    # and argument construction without starting Python/CUDA or training.
    data = tmp_path / "dataset"
    (data / "meta").mkdir(parents=True)
    (data / "meta/info.json").write_text("{}")
    stats = tmp_path / "stats.json"
    stats.write_text("{}")
    weights = tmp_path / "bootstrap.pt"
    weights.touch()
    cache = tmp_path / "cache"
    cache.mkdir()
    bins = tmp_path / "bin"
    bins.mkdir()
    for name, body in (("python", "exit 0"), ("bash", "printf '%s\\n' \"$@\"")):
        executable = bins / name
        executable.write_text("#!/bin/sh\n" + body + "\n")
        executable.chmod(0o755)
    env = dict(os.environ, PATH=f"{bins}:{os.environ['PATH']}", NNODES="1",
               H64_MICROBATCH=str(microbatch), FASTWAM_ROBOTWIN_DATA=str(data),
               FASTWAM_ROBOTWIN_STATS=str(stats), FASTWAM_ACTION_BACKBONE=str(weights),
               FASTWAM_TEXT_CACHE=str(cache), DIFFSYNTH_MODEL_BASE_PATH=str(tmp_path))
    result = subprocess.run(["/bin/bash", str(ROOT / "scripts/train_robotwin_h64.sh"),
                             str(nproc), str(tmp_path / "output")],
                            env=env, check=True, capture_output=True, text=True)
    arguments = result.stdout.splitlines()
    assert f"batch_size={microbatch}" in arguments
    assert f"gradient_accumulation_steps={accumulation}" in arguments
    assert "task=robotwin_uncond_3cam_384_h64_1e-4" in arguments
    assert nproc * microbatch * accumulation == 1024


@pytest.mark.parametrize("nproc,microbatch,nodes,extra", [
    (3, 16, 1, []), (8, 16, 2, []), (0, 16, 1, []),
    (8, 16, 1, ["batch_size=1"]),
    (8, 16, 1, ["++gradient_accumulation_steps=1"]),
])
def test_training_launcher_rejects_changed_batch_or_topology(nproc, microbatch, nodes, extra):
    env = dict(os.environ, H64_MICROBATCH=str(microbatch), NNODES=str(nodes))
    result = subprocess.run(["/bin/bash", str(ROOT / "scripts/train_robotwin_h64.sh"),
                             str(nproc), "/unused", *extra],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 2


@pytest.mark.parametrize("start", [0, 6, 69, 70])
def test_full_episode_starts_terminal_repeat_and_video_timestamps(start):
    ds = object.__new__(LeRobotDataset)
    ds.episode_data_index = {"from": torch.tensor([0]), "to": torch.tensor([71])}
    ds.delta_indices = {"action": list(range(64)), "observation.state": list(range(65)),
                        "observation.images.cam_high": list(range(65))}
    indices, masks = ds._get_query_indices(start, 0)
    for key, offsets in ds.delta_indices.items():
        assert indices[key] == [min(start + t, 70) for t in offsets]
        assert masks[key + "_is_pad"].tolist() == [start + t > 70 for t in offsets]
        values = torch.arange(71)[indices[key]]
        assert (values[masks[key + "_is_pad"]] == 70).all()
    # Production sampler shuffles every frame, with no full-future restriction.
    assert sorted(ResumableEpochSampler(range(71), 42, 1, 1)) == list(range(71))
    assert len(indices["observation.images.cam_high"][::4]) == 17


def test_dataset_keeps_terminal_start_and_aligns_proprio_mask():
    sample = {"pixel_values": torch.zeros(3, 65, 3, 4, 4),
              "action": torch.ones(64, 14), "proprio": torch.ones(65, 14),
              "action_is_pad": torch.arange(64) > 0,
              "proprio_is_pad": torch.arange(65) > 0,
              "image_is_pad": torch.arange(65) > 0, "instruction": "test"}
    class Base:
        presample_images = False
        calls = []
        def __getitem__(self, idx):
            self.calls.append(idx)
            return sample
    ds = object.__new__(RobotVideoDataset)
    ds.lerobot_dataset = Base()
    ds.skip_padding_as_possible = False
    ds.max_padding_retry = 3
    ds.video_sample_indices = list(range(0, 65, 4))
    ds.concat_multi_camera = "robotwin"
    ds.resize_transform = ds.crop_transform = ds.normalize_transform = lambda x: x
    ds.override_instruction = None
    ds.use_text_embed_cache = False
    result = ds._get(70)
    assert ds.lerobot_dataset.calls == [70]
    assert result["video"].shape == (3, 17, 384, 320)
    assert result["action"].shape == result["proprio"].shape == (64, 14)
    assert result["proprio_is_pad"].shape == result["action_is_pad"].shape == (64,)
    assert result["image_is_pad"].tolist() == [False] + [True] * 16


def test_video_padding_loss_and_gradients():
    model = SimpleNamespace(vae=SimpleNamespace(temporal_downsample_factor=4))
    pred = torch.tensor([1., 2., 30., 40.]).reshape(1, 1, 4, 1, 1).requires_grad_()
    # Slot 2 has one real sampled frame. Slots 3/4 are entirely padding.
    mask = torch.tensor([[False] * 6 + [True] * 11])
    loss = FastWAM._compute_video_loss_per_sample(model, pred, torch.zeros_like(pred), mask, False)
    assert loss.item() == 2.5
    loss.sum().backward()
    assert pred.grad.flatten().tolist() == [1., 2., 0., 0.]
    terminal = torch.tensor([[False] + [True] * 16])
    assert FastWAM._compute_video_loss_per_sample(model, pred, torch.zeros_like(pred), terminal, False).item() == 0


@torch.no_grad()
def test_real_vae_h64_has_five_causal_slots():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            vae = VideoVAE38_(dim=8, z_dim=4, dec_dim=8, num_res_blocks=1).eval()
            video = torch.randn(1, 3, 17, 32, 32)
        scale = [torch.zeros(4), torch.ones(4)]
        full = vae.encode(video, scale)
        assert full.shape == (1, 4, 5, 2, 2)
        for frames in (1, 5, 9, 13):
            prefix = vae.encode(video[:, :, :frames], scale)
            torch.testing.assert_close(prefix, full[:, :, :1 + (frames - 1) // 4])
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("horizon,slots", [(32, 2), (64, 4)])
def test_one_pass_kv_slots_leave_e24_n10_action_unchanged(tiny_model, horizon, slots):
    model, kwargs, vae_calls = tiny_model
    model.vae.temporal_downsample_factor = 4
    kwargs["action_horizon"] = horizon
    reference = model.infer_action(**kwargs)
    result = model.infer_action(**kwargs, future_video_noise=torch.zeros(1, 4, slots, 4, 4))
    torch.testing.assert_close(reference["action"], result["action"], atol=2e-6, rtol=2e-5)
    assert result["sampling"]["actual_nfe"] == 10
    assert result["action"][24:].shape == (horizon - 24, 7)
    assert len(vae_calls) == 2
    cache = result["future_video_cache"]
    assert [s["native_slot"] for s in cache["slots"]] == list(range(1, slots + 1))
    for slot in cache["slots"]:
        i = slot["native_slot"]
        assert slot["new_frame_offsets"] == list(range((i - 1) * 16 + 4, i * 16 + 1, 4))
        assert len(slot["video_k"]) == len(slot["video_v"]) == model.mot.num_layers
        assert all(t.shape[1] == cache["tokens_per_frame"] for t in slot["video_k"])


def test_policy_exports_tail_at_next_replan_without_reusing_it(capsys):
    policy = object.__new__(WorldActionRobotWinPolicy)
    policy.pending_actions = deque()
    policy.episode_count = 0
    policy._timing_rollout = {"infer_s": 0., "sim_s": 0.}
    policy.timing_enabled = False
    policy.horizon_audit_enabled = True
    policy.evaluation_task_config = "demo_clean"
    policy.action_horizon = 64
    policy.replan_steps = 24
    policy.num_inference_steps = 10
    policy.sigma_shift = 5.0
    policy.reset()
    action = torch.arange(64 * 14).reshape(64, 14).float()
    observed_tails = []
    def infer(**kwargs):
        observed_tails.append(policy.get_previous_action_tail())
        policy.last_normalized_action = action.clone()
        policy.actions_since_plan = 0
        policy.planning_calls += 1
        return action.numpy()
    policy._infer_action_chunk = infer
    env = SimpleNamespace(take_action_cnt=0, step_lim=25, eval_success=False,
                          task_name="test", test_num=0, get_instruction=lambda: "test")
    def take_action(value, action_type):
        env.take_action_cnt += 1
    env.take_action = take_action
    for _ in range(24):
        policy.step(env, {})
    torch.testing.assert_close(policy.get_previous_action_tail(), action[24:64])
    assert policy.should_request_observation()
    policy.step(env, {})
    assert observed_tails[0] is None
    torch.testing.assert_close(observed_tails[1], action[24:64])
    assert '"planning_calls": 2' in capsys.readouterr().out
    policy.reset()
    assert policy.get_previous_action_tail() is None


def test_h64_real_dit_training_backward_masks_padded_targets():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        common = dict(ffn_dim=48, text_dim=8, freq_dim=8, eps=1e-6,
                      num_heads=2, attn_head_dim=12, num_layers=2)
        video = WanVideoDiT(hidden_dim=24, in_dim=4, out_dim=4, patch_size=(1, 2, 2),
                            has_image_input=False, seperated_timestep=True,
                            video_attention_mask_mode="first_frame_causal", **common)
        action = ActionDiT(hidden_dim=16, action_dim=14, **common)
        vae = torch.nn.Identity()
        vae.temporal_downsample_factor = 4
        model = FastWAM(video, action, MoT({"video": video, "action": action}), vae,
                        text_dim=8, proprio_dim=14)
        # Fixed small latents isolate the real training objective and backward;
        # actual VAE causal indexing is tested separately above.
        model._encode_video_latents = lambda x, **kw: torch.ones(2, 4, 5, 4, 4)
        sample = {"video": torch.zeros(2, 3, 17, 16, 16),
                  "action": torch.ones(2, 64, 14), "proprio": torch.ones(2, 64, 14),
                  "context": torch.ones(2, 3, 8), "context_mask": torch.ones(2, 3, dtype=torch.bool),
                  "action_is_pad": torch.stack([torch.arange(64) >= 20, torch.arange(64) >= 1]),
                  "image_is_pad": torch.stack([torch.arange(17) >= 6, torch.arange(17) >= 1])}
        outputs = {}
        original = model._joint_denoise_core
        def capture(**kwargs):
            pv, pa = original(**kwargs)
            pv.retain_grad()
            pa.retain_grad()
            outputs.update(video=pv, action=pa)
            return pv, pa
        model._joint_denoise_core = capture
        optimizer = torch.optim.AdamW(model.dit.parameters(), lr=1e-4)
        before = action.action_encoder.weight.detach().clone()
        loss, metrics = model.training_loss(sample)
        assert torch.isfinite(loss) and metrics["loss_action"] > 0
        loss.backward()
        assert torch.count_nonzero(outputs["action"].grad[sample["action_is_pad"]]) == 0
        assert torch.count_nonzero(outputs["action"].grad[~sample["action_is_pad"]]) > 0
        assert torch.count_nonzero(outputs["video"].grad[0, :, 3:]) == 0
        assert torch.count_nonzero(outputs["video"].grad[1]) == 0
        optimizer.step()
        assert not torch.equal(before, action.action_encoder.weight)
    finally:
        torch.set_num_threads(threads)


def test_comparison_requires_complete_matched_conditions(tmp_path):
    import json
    roots = []
    for horizon in (32, 64):
        root = tmp_path / str(horizon)
        root.mkdir()
        roots.append(root)
        for phase in ("demo_clean", "demo_randomized"):
            record = dict(task="test", task_config=phase, episode_index=0, instruction="same",
                          success=horizon == 64, action_horizon=horizon, replan_steps=24,
                          num_inference_steps=10, sigma_shift=5.0, planning_calls=2, policy_steps=25)
            (root / f"eval_{phase}.log").write_text(
                "FASTWAM_HORIZON_EPISODE " + json.dumps(record) + "\n"
                + f"Success rate: {int(record['success'])}/1 => 0%, current seed: 4200000\n")
    a, b = [read_episodes(root, horizon) for root, horizon in zip(roots, (32, 64))]
    result = compare(a, b, ["test"], 1)
    assert result["summaries"]["overall"]["h64_only_successes"] == 2
    assert result["summaries"]["overall"]["h32_mean_planning_calls"] == 2
    with pytest.raises(ValueError, match="Incomplete"):
        compare(a, b, ["test"], 100)
    b.pop(next(iter(b)))
    with pytest.raises(ValueError, match="seed sets differ"):
        compare(a, b, ["test"], 1)


@pytest.mark.parametrize("sigma_shift", [1.0, None])
def test_comparison_rejects_wrong_or_unspecified_release_sigma(tmp_path, sigma_shift):
    import json
    record = dict(task="test", task_config="demo_clean", episode_index=0,
                  instruction="same", success=True, action_horizon=32, replan_steps=24,
                  num_inference_steps=10, sigma_shift=sigma_shift, planning_calls=2, policy_steps=25)
    (tmp_path / "eval_test.log").write_text(
        "FASTWAM_HORIZON_EPISODE " + json.dumps(record) + "\n"
        + "Success rate: 1/1 => 100%, current seed: 4200000\n")
    with pytest.raises(ValueError, match="sigma shift 5"):
        read_episodes(tmp_path, 32)
