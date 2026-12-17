import json
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "libero"))

from analyze_fixed_n_closed_loop import FIXED_NS, analyze
from oracle_dynamic_n_audit import OracleEpisodeRecorder, array_hash
from verify_fixed_n_closed_loop import verify


def _sampling(n: int):
    sigma = torch.linspace(1, 0, n + 1, dtype=torch.float32)
    return {
        "initial_noise": torch.zeros((32, 7), dtype=torch.float32),
        "initial_flow_state": torch.zeros((32, 7), dtype=torch.float32),
        "start_sigma": 1.0,
        "requested_nfe": n,
        "actual_nfe": n,
        "timesteps": sigma[:-1] * 1000,
        "deltas": torch.diff(sigma),
    }


def test_fixed_recorder_uses_actual_nfe_not_historical_ten(tmp_path):
    recorder = OracleEpisodeRecorder(
        output_root=tmp_path, mode="fixed", suite_name="libero_goal", task_id=0,
        episode_id=0, task_description="task", initial_state=np.zeros(8, dtype=np.float32),
        action_horizon=32, action_dim=7, replan_steps=10, seed=42,
        source_commit="commit", policy_checkpoint="checkpoint.pt",
        evaluation_settings={"num_inference_steps": 6}, oracle_delta=.01,
        save_observations=False,
    )
    action = torch.zeros((32, 7), dtype=torch.float32)
    recorder.begin_replan(
        env_step=30, raw_images={"agent": np.zeros((2, 2, 3), dtype=np.uint8)},
        raw_proprio=np.zeros(8, dtype=np.float32), normalized_proprio=torch.zeros((1, 8)),
        reference_action=action, reference_sampling=_sampling(6),
        selected_normalized_action=action,
        selected_execution_action=np.zeros((32, 7), dtype=np.float32), sweep=None,
    )
    for _ in range(10):
        recorder.add_executed_action(np.zeros(7, dtype=np.float32))
    path = recorder.finalize(success=True, final_env_step=40, termination_reason="success")
    payload = json.loads(path.read_text())
    assert payload["replans"][0]["selected_n"] == 6
    assert payload["replans"][0]["reference"]["sampling"]["actual_nfe"] == 6


def _write_fixed_episode(root: Path, n: int, suite: str, task_id: int, episode_id: int,
                         initial_hash: str, success: bool):
    path = root / "oracle_dynamic_n_audit/fixed/episodes"
    path.mkdir(parents=True, exist_ok=True)
    zero = np.zeros((32, 7), dtype=np.float32).tolist()
    sampling = _sampling(n)
    serial_sampling = {
        "start_sigma": 1.0, "requested_nfe": n, "actual_nfe": n,
        "timesteps": sampling["timesteps"].tolist(), "deltas": sampling["deltas"].tolist(),
    }
    payload = {
        "schema_version": 1, "mode": "fixed", "suite_name": suite,
        "task_id": task_id, "episode_id": episode_id,
        "task_description": f"{suite} task {task_id}", "initial_state_hash": initial_hash,
        "action_horizon": 32, "action_dim": 7, "replan_steps": 10, "seed": 42,
        "source_commit": "commit", "policy_checkpoint": "/checkpoint.pt",
        "evaluation_settings": {"num_inference_steps": n, "sigma_shift": 5.0,
            "rand_device": "cpu", "binarize_gripper": True,
            "compile_action_infer": True, "num_steps_wait": 30},
        "replans": [{"control_chunk_index": 0, "env_step": 30,
            "reference": {"normalized_action": zero, "sampling": serial_sampling},
            "sweep": None, "selected_n": n, "selected_normalized_action": zero,
            "selected_execution_action": zero, "executed_actions": [zero[0]],
            "num_actions_executed": 1, "terminated_after_chunk": True}],
        "success": success,
        "final_env_step": 30 if success else (730 if suite == "libero_10" else 430),
        "termination_reason": "success" if success else "max_steps",
    }
    stem = f"{suite}_task{task_id:02d}_episode{episode_id:03d}.json"
    (path / stem).write_text(json.dumps(payload))


def _write_task_results(root: Path, episodes: dict):
    for suite in ("libero_10", "libero_goal", "libero_object", "libero_spatial"):
        directory = root / suite
        directory.mkdir(parents=True, exist_ok=True)
        for task_id in range(3):
            successes = sum(episodes[(suite, task_id, episode_id)] for episode_id in range(3))
            (directory / f"gpu0_task{task_id}_results.json").write_text(json.dumps({
                "task_suite": suite, "task_id": task_id,
                "total_episodes": 3, "successes": successes,
            }))
    worker = root / ".worker_pool"
    worker.mkdir(); (worker / "failed_tasks.txt").write_text("")


def test_full_fixed_n_analysis_and_independent_verification(tmp_path):
    fixed_roots = {n: tmp_path / f"fixed{n}" for n in FIXED_NS}
    fixed10_root = tmp_path / "fixed10"
    adaptive_root = tmp_path / "adaptive"
    adaptive_dir = adaptive_root / "adaptive_closed_loop/episodes"
    adaptive_dir.mkdir(parents=True)
    outcomes = {n: {} for n in (*FIXED_NS, 10)}
    adaptive_outcomes = {}
    index = 0
    for suite in ("libero_10", "libero_goal", "libero_object", "libero_spatial"):
        for task_id in range(3):
            for episode_id in range(3):
                key = (suite, task_id, episode_id)
                initial_hash = array_hash(np.asarray([index], dtype=np.float32))
                outcomes[5][key] = index < 30
                outcomes[6][key] = index < 34
                outcomes[7][key] = index < 35
                outcomes[10][key] = index < 35
                adaptive_outcomes[key] = index < 34
                for n in FIXED_NS:
                    _write_fixed_episode(fixed_roots[n], n, *key, initial_hash, outcomes[n][key])
                _write_fixed_episode(fixed10_root, 10, *key, initial_hash, outcomes[10][key])
                adaptive = {
                    "suite_name": suite, "task_id": task_id, "episode_id": episode_id,
                    "task_description": f"{suite} task {task_id}",
                    "initial_state_hash": initial_hash, "seed": 42,
                    "policy_checkpoint": "/checkpoint.pt", "action_horizon": 32,
                    "action_dim": 7, "replan_steps": 10,
                    "success": adaptive_outcomes[key],
                    "final_env_step": 30 if adaptive_outcomes[key] else (
                        730 if suite == "libero_10" else 430
                    ),
                    "termination_reason": (
                        "success" if adaptive_outcomes[key] else "max_steps"
                    ),
                    "replans": [{"adaptive_nfe": 6}],
                }
                stem = f"{suite}_task{task_id:02d}_episode{episode_id:03d}.json"
                (adaptive_dir / stem).write_text(json.dumps(adaptive))
                index += 1
    for n in FIXED_NS:
        _write_task_results(fixed_roots[n], outcomes[n])
    report = tmp_path / "report"
    summary = analyze(fixed_roots, fixed10_root, adaptive_root, report)
    assert summary["closest_fixed_n_to_adaptive"] == 6
    assert summary["methods"]["Fixed-5"]["successes"] == 30
    assert summary["methods"]["Fixed-6"]["successes"] == 34
    assert summary["methods"]["Fixed-7"]["successes"] == 35
    current_checkpoint = tmp_path / "current" / "checkpoint.pt"
    reference_checkpoint = tmp_path / "reference" / "checkpoint.pt"
    current_checkpoint.parent.mkdir()
    reference_checkpoint.parent.mkdir()
    current_checkpoint.write_bytes(b"same checkpoint")
    reference_checkpoint.write_bytes(b"same checkpoint")
    checked = verify(
        fixed_roots, fixed10_root, adaptive_root, report,
        current_checkpoint, reference_checkpoint,
    )
    assert checked["verified"] and checked["prefix_truncation_used"] is False
    assert {path.name for path in report.iterdir()} == {
        "README.md", "episode_results.csv", "per_task_summary.csv",
        "matched_comparison.csv", "compute_summary.csv", "VERIFICATION.json",
    }
