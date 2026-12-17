"""Completion gate for the selected 12-task, three-trial oracle audit.

Run after analyze_oracle_dynamic_n_audit.py; validates raw provenance and coverage
in addition to that analyzer's independent error/decision recomputation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def digest(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(value.dtype).encode())
    h.update(str(value.shape).encode())
    h.update(value.tobytes())
    return h.hexdigest()


def verify(root: Path, *, oracle_delta: float = .01, baseline_root: Path | None = None,
           oracle_root: Path | None = None):
    expected = {(suite, task, episode) for suite in
                ("libero_10", "libero_goal", "libero_object", "libero_spatial")
                for task in range(3) for episode in range(3)}
    stats = json.loads(Path("/data/ckpt/FastWAM/fastwam_release/libero_uncond_2cam224_dataset_stats.json").read_text())
    amin = torch.tensor(stats["action"]["default"]["global_min"], dtype=torch.float32)
    amax = torch.tensor(stats["action"]["default"]["global_max"], dtype=torch.float32)
    input_range = amax - amin
    ignored = input_range < 1e-4
    input_range[ignored] = 2.0
    scale = 2.0 / input_range
    offset = -1.0 - scale * amin
    offset[ignored] = -amin[ignored]
    result = {"episodes": {}, "states": {}, "candidate_chunks": 0,
              "observation_files_verified": 0, "failures": {}}
    for mode, folder in (("fixed", "fixed_n10"), ("oracle", "oracle_delta_001")):
        phase_root = (baseline_root if mode == "fixed" else oracle_root) or root / folder
        episode_dir = phase_root / "oracle_dynamic_n_audit" / mode / "episodes"
        paths = sorted(episode_dir.glob("*.json"))
        episodes = [json.loads(p.read_text()) for p in paths]
        identities = [(e["suite_name"], e["task_id"], e["episode_id"]) for e in episodes]
        assert len(identities) == len(set(identities)) == 36
        assert set(identities) == expected
        task_results = list(phase_root.glob("*/gpu*_task*_results.json"))
        assert len(task_results) == 12
        for task_file in task_results:
            task = json.loads(task_file.read_text())
            group = [e for e in episodes if e["suite_name"] == task["task_suite"] and e["task_id"] == task["task_id"]]
            assert len(group) == task["total_episodes"] == 3
            assert sum(e["success"] for e in group) == task["successes"]
        assert not (phase_root / ".worker_pool" / "failed_tasks.txt").read_text().strip()
        result["episodes"][mode] = len(episodes)
        result["states"][mode] = sum(len(e["replans"]) for e in episodes)
        result["failures"][mode] = [identities[i] for i, e in enumerate(episodes) if not e["success"]]
        for path, ep in zip(paths, episodes):
            assert ep["action_horizon"] == 32 and ep["action_dim"] == 7 and ep["replan_steps"] == 10
            if mode == "oracle":
                assert ep["oracle_delta"] == oracle_delta
            assert ep["termination_reason"] == ("success" if ep["success"] else "max_steps")
            noise = torch.randn((1, 32, 7), generator=torch.Generator().manual_seed(ep["seed"]), dtype=torch.float32)[0].numpy()
            for index, state in enumerate(ep["replans"]):
                assert state["control_chunk_index"] == index
                if index:
                    previous = ep["replans"][index - 1]
                    assert state["env_step"] == previous["env_step"] + previous["num_actions_executed"]
                    assert previous["num_actions_executed"] == 10
                assert 0 < state["num_actions_executed"] <= 10
                assert len(state["executed_actions"]) == state["num_actions_executed"]
                assert state["episode_success"] == ep["success"]
                assert state["terminated_after_chunk"] == (index == len(ep["replans"]) - 1)
                assert digest(noise) == state["initial_noise_hash"]
                obs_path = path.parent / state["observation_file"]
                with np.load(obs_path, allow_pickle=False) as obs:
                    for key, value in state["observation_hashes"].items():
                        assert digest(obs["image_" + key]) == value
                    assert digest(obs["raw_proprio"]) == state["raw_proprio_hash"]
                    assert digest(obs["normalized_proprio"]) == state["normalized_proprio_hash"]
                result["observation_files_verified"] += 1
                if mode == "oracle":
                    sweep = state["sweep"]
                    assert sweep["initial_noise_hash"] == state["initial_noise_hash"]
                    assert [c["nfe"] for c in sweep["candidates"]] == list(range(1, 11))
                    candidate = sweep["candidates"][state["selected_n"] - 1]["normalized_action"]
                    assert np.array_equal(candidate, state["selected_normalized_action"])
                    assert np.array_equal(sweep["candidates"][-1]["normalized_action"], state["reference"]["normalized_action"])
                    result["candidate_chunks"] += 10
                else:
                    assert state["sweep"] is None and state["selected_n"] == 10
                    assert np.array_equal(state["selected_normalized_action"], state["reference"]["normalized_action"])
                action = (torch.tensor(state["selected_normalized_action"], dtype=torch.float32) - offset) / scale
                action[:, -1] = -(action[:, -1] * 2 - 1)
                action[:, -1] = torch.sign(action[:, -1])
                np.testing.assert_array_equal(action.numpy(), np.asarray(state["selected_execution_action"], dtype=np.float32))
                np.testing.assert_array_equal(action.numpy()[:state["num_actions_executed"]], np.asarray(state["executed_actions"], dtype=np.float32))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--oracle-delta", type=float, default=.01)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--oracle", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.root, oracle_delta=args.oracle_delta,
                            baseline_root=args.baseline, oracle_root=args.oracle), indent=2))
