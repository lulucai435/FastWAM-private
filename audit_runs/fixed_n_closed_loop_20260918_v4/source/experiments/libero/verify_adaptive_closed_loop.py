"""Independent completion gate for Phase-3 closed-loop adaptive integration."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from adaptive_closed_loop import array_hash
from analyze_adaptive_closed_loop import EXPECTED_IDENTITIES


def _csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _episodes(path: Path) -> dict[tuple[str, int, int], dict]:
    result = {}
    for episode_path in sorted(path.glob("*.json")):
        row = json.loads(episode_path.read_text())
        key = (row["suite_name"], int(row["task_id"]), int(row["episode_id"]))
        assert key not in result
        result[key] = row
    assert set(result) == EXPECTED_IDENTITIES
    return result


def _close(left, right, atol=1e-8):
    assert abs(float(left) - float(right)) <= atol, (left, right)


def verify(baseline_root: Path, adaptive_root: Path, report_root: Path) -> dict:
    baseline = _episodes(
        baseline_root / "oracle_dynamic_n_audit" / "fixed" / "episodes"
    )
    adaptive = _episodes(adaptive_root / "adaptive_closed_loop" / "episodes")
    planning_nfe = []
    adaptive_total_nfe = 0
    fixed_total_nfe = 0
    for key in sorted(EXPECTED_IDENTITIES):
        fixed = baseline[key]
        episode = adaptive[key]
        assert episode["method"] == "adaptive_phase2_unchanged"
        assert episode["initial_state_hash"] == fixed["initial_state_hash"]
        assert episode["seed"] == fixed["seed"] == 42
        assert episode["policy_checkpoint"] == fixed["policy_checkpoint"]
        assert (episode["action_horizon"], episode["action_dim"], episode["replan_steps"]) == (32, 7, 10)
        assert episode["controller"] == {"atol": .001, "rtol": .01, "rho_max": 4.0}
        assert episode["termination_reason"] == ("success" if episode["success"] else "max_steps")
        assert episode["num_plans"] == len(episode["replans"])
        fixed_total_nfe += 10 * len(fixed["replans"])
        noise = torch.randn(
            (1, 32, 7), generator=torch.Generator().manual_seed(42), dtype=torch.float32
        )[0]
        for index, row in enumerate(episode["replans"]):
            assert int(row["control_chunk_index"]) == index
            assert row["initial_noise_hash"] == array_hash(noise)
            nfe = int(row["adaptive_nfe"])
            planning_nfe.append(nfe)
            adaptive_total_nfe += nfe
            controller = row["controller"]
            assert controller["atol"] == .001 and controller["rtol"] == .01
            assert controller["rho_max"] == 4.0 and controller["estimator_extra_nfe"] == 0
            assert controller["real_action_dit_nfe"] == nfe
            sigma = np.asarray(controller["sigma"], dtype=np.float64)
            proper10 = np.asarray(controller["proper10_sigma"], dtype=np.float64)
            steps = controller["steps"]
            assert len(steps) == nfe and len(sigma) == nfe + 1
            assert sigma[0] == proper10[0] == 1 and sigma[-1] == proper10[-1] == 0
            assert np.all(np.diff(sigma) < 0) and np.all(np.diff(proper10) < 0)
            _close(controller["bootstrap_q"], proper10[0] - proper10[1])
            for step_index, step in enumerate(steps):
                assert int(step["step_idx"]) == step_index
                _close(step["sigma_prev"], sigma[step_index])
                _close(step["sigma_cur"], sigma[step_index + 1])
                _close(step["q_selected"], sigma[step_index] - sigma[step_index + 1])
                if step_index:
                    assert step["controller_step"]
                    assert float(step["estimated_error"]) <= 1 + 1e-8
                    assert float(step["rho_selected"]) <= 4 + 1e-8
                    assert int(step["estimator_extra_nfe"]) == 0
            execution = np.asarray(row["execution_action"], dtype=np.float32)
            executed = np.asarray(row["executed_actions"], dtype=np.float32)
            assert execution.shape == (32, 7)
            assert 0 < int(row["num_actions_executed"]) <= 10
            assert executed.shape == (int(row["num_actions_executed"]), 7)
            np.testing.assert_array_equal(executed, execution[:len(executed)])
            if index:
                previous = episode["replans"][index - 1]
                assert row["env_step"] == previous["env_step"] + previous["num_actions_executed"]
                assert previous["num_actions_executed"] == 10
            assert bool(row["terminated_after_chunk"]) == (index == len(episode["replans"]) - 1)
        assert episode["total_action_dit_nfe"] == sum(
            int(row["adaptive_nfe"]) for row in episode["replans"]
        )

    task_results = list(adaptive_root.glob("*/gpu*_task*_results.json"))
    assert len(task_results) == 12
    for path in task_results:
        task = json.loads(path.read_text())
        episodes = [
            row for key, row in adaptive.items()
            if key[0] == task["task_suite"] and key[1] == int(task["task_id"])
        ]
        assert len(episodes) == int(task["total_episodes"]) == 3
        assert sum(row["success"] for row in episodes) == int(task["successes"])
    failed = adaptive_root / ".worker_pool" / "failed_tasks.txt"
    assert failed.is_file() and not failed.read_text().strip()

    required = {
        "README.md", "method_comparison.csv", "matched_episodes.csv",
        "adaptive_planning.csv", "summary.json",
    }
    assert required <= {path.name for path in report_root.iterdir()}
    matched = _csv(report_root / "matched_episodes.csv")
    planning = _csv(report_root / "adaptive_planning.csv")
    methods = {row["method"]: row for row in _csv(report_root / "method_comparison.csv")}
    assert len(matched) == 36 and len(planning) == len(planning_nfe)
    assert sum(int(row["adaptive_nfe"]) for row in planning) == adaptive_total_nfe
    assert int(methods["Fixed-10"]["planning_calls"]) == sum(len(row["replans"]) for row in baseline.values())
    assert int(methods["Adaptive"]["planning_calls"]) == len(planning_nfe)
    _close(methods["Fixed-10"]["mean_nfe_per_planning"], 10)
    _close(methods["Adaptive"]["mean_nfe_per_planning"], np.mean(planning_nfe))
    _close(methods["Fixed-10"]["mean_total_nfe_per_episode"], fixed_total_nfe / 36)
    _close(methods["Adaptive"]["mean_total_nfe_per_episode"], adaptive_total_nfe / 36)
    summary = json.loads((report_root / "summary.json").read_text())
    assert summary["numerical_calibration_claim"] is False
    assert summary["controller_unchanged_from_phase2"] is True
    readme = (report_root / "README.md").read_text()
    for phrase in (
        "Fixed-10 SR", "Adaptive SR", "Adaptive mean NFE/planning",
        "Mean total NFE/episode", "Matched failures", "Worth continuing?",
    ):
        assert phrase in readme

    report = {
        "verified": True,
        "matched_episodes": 36,
        "tasks": 12,
        "suites": 4,
        "adaptive_planning_calls": len(planning_nfe),
        "adaptive_action_dit_nfe": adaptive_total_nfe,
        "fixed10_action_dit_nfe": fixed_total_nfe,
        "controller": {"atol": .001, "rtol": .01, "rho_max": 4.0},
        "same_initial_states": True,
        "same_environment_seed": True,
        "same_checkpoint": True,
        "same_execution_horizon": True,
        "all_adaptive_paths_sigma1_to_0": True,
        "estimator_extra_nfe": 0,
    }
    (report_root / "VERIFICATION.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--adaptive", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    verify(args.baseline, args.adaptive, args.report)


if __name__ == "__main__":
    main()
