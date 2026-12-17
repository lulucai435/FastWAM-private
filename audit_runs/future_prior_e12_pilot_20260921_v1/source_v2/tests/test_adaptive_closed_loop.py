import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/libero"))

from adaptive_closed_loop import adaptive_integration_enabled, array_hash, run_adaptive_inference
from analyze_adaptive_closed_loop import analyze
from verify_adaptive_closed_loop import verify


class Config(dict):
    pass


class Scheduler:
    num_train_timesteps = 1000

    def build_inference_schedule(self, num_inference_steps, device, dtype, shift_override=None, **_):
        shift = 5.0 if shift_override is None else float(shift_override)
        u = torch.linspace(1, 0, num_inference_steps + 1, device=device, dtype=torch.float32)
        sigma = shift * u / (1 + (shift - 1) * u)
        return sigma[:-1].to(dtype) * 1000, torch.diff(sigma).to(dtype)


class FakeModel:
    def __init__(self):
        self.device = torch.device("cpu")
        self.torch_dtype = torch.float32
        self.infer_action_scheduler = Scheduler()
        self.action_expert = type("ActionExpert", (), {"action_dim": 7})()

    def _denoise_action_with_video_cache(self, **kwargs):
        x = kwargs["latents_action"]
        sigma = kwargs["timestep_action"].reshape(-1, 1, 1) / 1000
        return sigma.expand_as(x).clone()

    def infer_action(self, *, action_horizon, num_inference_steps, initial_noise=None,
                     seed=None, sigma_shift=None, return_sampling_metadata=False, **_):
        if initial_noise is None:
            noise = torch.zeros((action_horizon, 7), dtype=torch.float32)
        else:
            noise = torch.as_tensor(initial_noise, dtype=torch.float32)
        x = noise.unsqueeze(0).clone()
        timesteps, deltas = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps, self.device, self.torch_dtype, shift_override=sigma_shift,
        )
        saved = {
            "context": torch.zeros((1, 1, 1)),
            "context_mask": torch.ones((1, 1), dtype=torch.bool),
            "video_cache_k": [torch.zeros((1, 1, 1))],
            "video_cache_v": [torch.zeros((1, 1, 1))],
            "action_attention_mask": torch.ones((action_horizon, action_horizon + 1), dtype=torch.bool),
        }
        for timestep, delta in zip(timesteps, deltas):
            velocity = self._denoise_action_with_video_cache(
                latents_action=x,
                timestep_action=timestep.reshape(1),
                **saved,
            )
            x = x + delta * velocity
        result = {"action": x[0]}
        if return_sampling_metadata:
            result["sampling"] = {
                "initial_noise": noise,
                "initial_flow_state": noise,
                "start_sigma": 1.0,
                "requested_nfe": num_inference_steps,
                "actual_nfe": num_inference_steps,
                "timesteps": timesteps,
                "deltas": deltas,
            }
        return result


def infer_kwargs():
    return {
        "prompt": "task", "input_image": torch.zeros((1, 3, 2, 2)),
        "action_horizon": 32, "proprio": torch.zeros((1, 8)),
        "negative_prompt": "", "text_cfg_scale": 1.0,
        "num_inference_steps": 10, "sigma_shift": 5.0, "seed": 42,
        "rand_device": "cpu", "tiled": False, "compile_action_infer": True,
    }


def test_phase2_controller_is_reused_and_zero_extra_nfe():
    result = run_adaptive_inference(model=FakeModel(), infer_kwargs=infer_kwargs())
    controller = result["adaptive_controller"]
    assert result["action"].shape == (32, 7)
    assert result["sampling"]["actual_nfe"] == controller["real_action_dit_nfe"]
    assert controller["estimator_extra_nfe"] == 0
    assert controller["sigma"][0] == 1 and controller["sigma"][-1] == 0
    assert controller["bootstrap_q"] == pytest.approx(
        controller["proper10_sigma"][0] - controller["proper10_sigma"][1]
    )
    assert all(step["estimated_error"] <= 1 for step in controller["steps"][1:])
    assert all(step["rho_selected"] <= 4 for step in controller["steps"][1:])


def test_controller_configuration_is_frozen():
    cfg = Config(ADAPTIVE_INTEGRATION={"enabled": True, "atol": .001, "rtol": .01, "rho_max": 4.0})
    assert adaptive_integration_enabled(cfg)
    cfg["ADAPTIVE_INTEGRATION"]["rho_max"] = 5
    with pytest.raises(ValueError, match="controller is frozen"):
        adaptive_integration_enabled(cfg)


def test_full_matched_analysis_and_verification(tmp_path):
    baseline = tmp_path / "fixed"
    adaptive = tmp_path / "adaptive"
    baseline_eps = baseline / "oracle_dynamic_n_audit/fixed/episodes"
    adaptive_eps = adaptive / "adaptive_closed_loop/episodes"
    baseline_eps.mkdir(parents=True)
    adaptive_eps.mkdir(parents=True)
    inferred = run_adaptive_inference(model=FakeModel(), infer_kwargs=infer_kwargs())
    controller = inferred["adaptive_controller"]
    nfe = int(controller["real_action_dit_nfe"])
    noise = torch.randn((1, 32, 7), generator=torch.Generator().manual_seed(42), dtype=torch.float32)[0]
    noise_hash = array_hash(noise)
    zero_actions = np.zeros((32, 7), dtype=np.float32).tolist()
    suites = ("libero_10", "libero_goal", "libero_object", "libero_spatial")
    for suite_index, suite in enumerate(suites):
        for task_id in range(3):
            result_dir = adaptive / suite
            result_dir.mkdir(parents=True, exist_ok=True)
            successes = 0
            for episode_id in range(3):
                stem = f"{suite}_task{task_id:02d}_episode{episode_id:03d}"
                initial_hash = array_hash(np.array([suite_index, task_id, episode_id], dtype=np.float32))
                success = not (suite == "libero_10" and task_id == 1 and episode_id == 2)
                successes += int(success)
                fixed = {
                    "suite_name": suite, "task_id": task_id, "episode_id": episode_id,
                    "task_description": f"{suite} task {task_id}", "initial_state_hash": initial_hash,
                    "action_horizon": 32, "action_dim": 7, "replan_steps": 10,
                    "seed": 42, "policy_checkpoint": "/checkpoint.pt", "success": success,
                    "evaluation_settings": {"num_inference_steps": 10, "sigma_shift": 5.0,
                        "rand_device": "cpu", "binarize_gripper": True,
                        "compile_action_infer": True, "num_steps_wait": 30},
                    "replans": [{"selected_n": 10}],
                }
                adaptive_episode = {
                    "schema_version": 1, "method": "adaptive_phase2_unchanged",
                    "suite_name": suite, "task_id": task_id, "episode_id": episode_id,
                    "task_description": f"{suite} task {task_id}", "initial_state_hash": initial_hash,
                    "action_horizon": 32, "action_dim": 7, "replan_steps": 10,
                    "seed": 42, "source_commit": "commit", "policy_checkpoint": "/checkpoint.pt",
                    "controller": {"atol": .001, "rtol": .01, "rho_max": 4.0},
                    "evaluation_settings": {"baseline_num_inference_steps": 10, "sigma_shift": 5.0,
                        "rand_device": "cpu", "binarize_gripper": True,
                        "compile_action_infer": False, "num_steps_wait": 30},
                    "replans": [{"control_chunk_index": 0, "env_step": 30,
                        "adaptive_nfe": nfe, "initial_noise_hash": noise_hash,
                        "normalized_action": zero_actions, "execution_action": zero_actions,
                        "controller": controller, "executed_actions": [zero_actions[0]],
                        "num_actions_executed": 1, "terminated_after_chunk": True}],
                    "success": success, "final_env_step": 30,
                    "termination_reason": "success" if success else "max_steps",
                    "num_plans": 1, "total_action_dit_nfe": nfe,
                }
                (baseline_eps / f"{stem}.json").write_text(json.dumps(fixed))
                (adaptive_eps / f"{stem}.json").write_text(json.dumps(adaptive_episode))
            (result_dir / f"gpu0_task{task_id}_results.json").write_text(json.dumps({
                "task_suite": suite, "task_id": task_id, "total_episodes": 3,
                "successes": successes,
            }))
    worker = adaptive / ".worker_pool"
    worker.mkdir(); (worker / "failed_tasks.txt").write_text("")
    report = tmp_path / "report"
    summary = analyze(baseline, adaptive, report)
    assert summary["fixed10"]["episodes"] == summary["adaptive"]["episodes"] == 36
    checked = verify(baseline, adaptive, report)
    assert checked["verified"] and checked["matched_episodes"] == 36
    assert (report / "VERIFICATION.json").is_file()
