"""Independent completion gate for matched Fixed-5/6/7 closed-loop baselines."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_fixed_n_closed_loop import EXPECTED_IDENTITIES, FIXED_NS


FINAL_STEP_LIMIT = {
    "libero_10": 730,
    "libero_goal": 430,
    "libero_object": 430,
    "libero_spatial": 430,
}


def _episodes(root: Path, expected: set[tuple[str, int, int]]) -> dict[tuple[str, int, int], dict]:
    result = {}
    path = root / "oracle_dynamic_n_audit" / "fixed" / "episodes"
    for episode_path in sorted(path.glob("*.json")):
        episode = json.loads(episode_path.read_text())
        key = (episode["suite_name"], int(episode["task_id"]), int(episode["episode_id"]))
        assert key not in result
        result[key] = episode
    assert set(result) == expected, (set(result), expected)
    return result


def _csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_schedule(sampling: dict, n: int) -> None:
    assert float(sampling["start_sigma"]) == 1.0
    assert int(sampling["requested_nfe"]) == int(sampling["actual_nfe"]) == n
    timesteps = np.asarray(sampling["timesteps"], dtype=np.float64)
    deltas = np.asarray(sampling["deltas"], dtype=np.float64)
    assert timesteps.shape == deltas.shape == (n,)
    assert abs(timesteps[0] - 1000.0) <= 1e-3
    assert np.all(np.diff(timesteps) < 0)
    assert np.all(deltas < 0)
    sigma = np.r_[1.0, 1.0 + np.cumsum(deltas)]
    assert np.all(np.diff(sigma) < 0)
    assert abs(sigma[-1]) <= 2e-3


def _validate_fixed_collection(
    root: Path,
    n: int,
    expected: set[tuple[str, int, int]],
    references: dict[tuple[str, int, int], dict] | None = None,
) -> tuple[dict, list[int]]:
    episodes = _episodes(root, expected)
    plans: list[int] = []
    for key in sorted(expected):
        episode = episodes[key]
        assert episode["mode"] == "fixed"
        assert int(episode["evaluation_settings"]["num_inference_steps"]) == n
        assert episode["termination_reason"] == ("success" if episode["success"] else "max_steps")
        assert int(episode["final_env_step"]) <= FINAL_STEP_LIMIT[key[0]]
        if not episode["success"]:
            assert int(episode["final_env_step"]) == FINAL_STEP_LIMIT[key[0]]
        assert (int(episode["action_horizon"]), int(episode["action_dim"]), int(episode["replan_steps"])) == (32, 7, 10)
        if references is not None:
            reference = references[key]
            assert episode["task_description"] == reference["task_description"]
            assert episode["initial_state_hash"] == reference["initial_state_hash"]
            assert episode["seed"] == reference["seed"] == 42
            assert Path(episode["policy_checkpoint"]).name == Path(reference["policy_checkpoint"]).name
            fixed_eval = episode["evaluation_settings"]
            reference_eval = reference["evaluation_settings"]
            for name in ("sigma_shift", "rand_device", "binarize_gripper", "compile_action_infer", "num_steps_wait"):
                assert fixed_eval[name] == reference_eval[name], (n, key, name)
        for index, replan in enumerate(episode["replans"]):
            assert int(replan["control_chunk_index"]) == index
            assert replan["sweep"] is None
            assert int(replan["selected_n"]) == n
            _validate_schedule(replan["reference"]["sampling"], n)
            np.testing.assert_array_equal(
                np.asarray(replan["reference"]["normalized_action"], dtype=np.float32),
                np.asarray(replan["selected_normalized_action"], dtype=np.float32),
            )
            execution = np.asarray(replan["selected_execution_action"], dtype=np.float32)
            executed = np.asarray(replan["executed_actions"], dtype=np.float32)
            count = int(replan["num_actions_executed"])
            assert execution.shape == (32, 7)
            assert 0 < count <= 10 and executed.shape == (count, 7)
            np.testing.assert_array_equal(executed, execution[:count])
            assert bool(replan["terminated_after_chunk"]) == (index == len(episode["replans"]) - 1)
            if index:
                previous = episode["replans"][index - 1]
                assert int(replan["env_step"]) == int(previous["env_step"]) + int(previous["num_actions_executed"])
                assert int(previous["num_actions_executed"]) == 10
        plans.append(len(episode["replans"]))

    if expected == EXPECTED_IDENTITIES:
        task_results = list(root.glob("*/gpu*_task*_results.json"))
        assert len(task_results) == 12
        for result_path in task_results:
            task = json.loads(result_path.read_text())
            matching = [
                row for key, row in episodes.items()
                if key[0] == task["task_suite"] and key[1] == int(task["task_id"])
            ]
            assert len(matching) == int(task["total_episodes"]) == 3
            assert sum(bool(row["success"]) for row in matching) == int(task["successes"])
        failed = root / ".worker_pool" / "failed_tasks.txt"
        assert failed.is_file() and not failed.read_text().strip()
    return episodes, plans


def verify(
    fixed_roots: dict[int, Path], baseline_root: Path, adaptive_root: Path, report: Path,
    current_checkpoint: Path, reference_checkpoint: Path,
) -> dict:
    checkpoint_sha256 = _sha256(current_checkpoint)
    assert checkpoint_sha256 == _sha256(reference_checkpoint)
    baseline = _episodes(baseline_root, EXPECTED_IDENTITIES)
    adaptive_path = adaptive_root / "adaptive_closed_loop" / "episodes"
    adaptive = {}
    for path in sorted(adaptive_path.glob("*.json")):
        row = json.loads(path.read_text())
        adaptive[(row["suite_name"], int(row["task_id"]), int(row["episode_id"]))] = row
    assert set(adaptive) == EXPECTED_IDENTITIES
    for key in sorted(EXPECTED_IDENTITIES):
        reference = baseline[key]
        adaptive_episode = adaptive[key]
        for episode in (reference, adaptive_episode):
            assert episode["termination_reason"] == ("success" if episode["success"] else "max_steps")
            assert int(episode["final_env_step"]) <= FINAL_STEP_LIMIT[key[0]]
            if not episode["success"]:
                assert int(episode["final_env_step"]) == FINAL_STEP_LIMIT[key[0]]
        assert adaptive_episode["task_description"] == reference["task_description"]
        assert adaptive_episode["seed"] == reference["seed"] == 42
        assert adaptive_episode["policy_checkpoint"] == reference["policy_checkpoint"]
        assert Path(reference["policy_checkpoint"]).name == reference_checkpoint.name
        assert (
            int(adaptive_episode["action_horizon"]),
            int(adaptive_episode["action_dim"]),
            int(adaptive_episode["replan_steps"]),
        ) == (32, 7, 10)

    fixed = {}
    plan_counts = {}
    for n in FIXED_NS:
        fixed[n], plan_counts[n] = _validate_fixed_collection(
            fixed_roots[n], n, EXPECTED_IDENTITIES, baseline
        )
        for key in EXPECTED_IDENTITIES:
            assert fixed[n][key]["initial_state_hash"] == adaptive[key]["initial_state_hash"]
            assert Path(fixed[n][key]["policy_checkpoint"]).name == current_checkpoint.name

    required = {
        "README.md", "episode_results.csv", "per_task_summary.csv",
        "matched_comparison.csv", "compute_summary.csv",
    }
    assert required <= {path.name for path in report.iterdir()}
    episode_rows = _csv(report / "episode_results.csv")
    task_rows = _csv(report / "per_task_summary.csv")
    matched_rows = _csv(report / "matched_comparison.csv")
    compute_rows = {row["method"]: row for row in _csv(report / "compute_summary.csv")}
    assert len(episode_rows) == 108 and len(task_rows) == 36 and len(matched_rows) == 36
    assert set(compute_rows) == {"Fixed-5", "Fixed-6", "Fixed-7", "Fixed-10", "Adaptive"}
    for n in FIXED_NS:
        method = f"Fixed-{n}"
        episodes = fixed[n]
        successes = sum(bool(row["success"]) for row in episodes.values())
        total_nfe = n * sum(plan_counts[n])
        row = compute_rows[method]
        assert int(row["successes"]) == successes
        assert int(row["planning_calls"]) == sum(plan_counts[n])
        assert float(row["mean_nfe_per_planning"]) == n
        assert abs(float(row["mean_total_nfe_per_episode"]) - total_nfe / 36) <= 1e-8
    assert int(compute_rows["Fixed-10"]["successes"]) == sum(bool(row["success"]) for row in baseline.values())
    assert int(compute_rows["Adaptive"]["successes"]) == sum(bool(row["success"]) for row in adaptive.values())
    adaptive_compute = compute_rows["Adaptive"]
    closest_n = min(
        FIXED_NS,
        key=lambda n: abs(n - float(adaptive_compute["mean_nfe_per_planning"])),
    )
    assert closest_n == 6
    closest_compute = compute_rows[f"Fixed-{closest_n}"]
    adaptive_success = float(adaptive_compute["success_rate"])
    fixed_success = float(closest_compute["success_rate"])
    adaptive_nfe = float(adaptive_compute["mean_total_nfe_per_episode"])
    fixed_nfe = float(closest_compute["mean_total_nfe_per_episode"])
    adaptive_dominates = (
        adaptive_success >= fixed_success and adaptive_nfe <= fixed_nfe
        and (adaptive_success > fixed_success or adaptive_nfe < fixed_nfe)
    )
    fixed_dominates = (
        fixed_success >= adaptive_success and fixed_nfe <= adaptive_nfe
        and (fixed_success > adaptive_success or fixed_nfe < adaptive_nfe)
    )
    verdict = (
        "Adaptive dominates the compute-matched fixed baseline."
        if adaptive_dominates else
        f"Fixed-{closest_n} dominates Adaptive."
        if fixed_dominates else
        "No clear Pareto dominance between Adaptive and the compute-matched fixed baseline."
    )
    readme = (report / "README.md").read_text()
    for phrase in ("Fixed-5 SR", "Fixed-6 SR", "Fixed-7 SR", "Closest fixed-N", "Does Adaptive outperform"):
        assert phrase in readme
    assert verdict in readme

    result = {
        "verified": True,
        "matched_episodes_per_method": 36,
        "tasks": 12,
        "suites": 4,
        "proper_full_span_samplers": {f"Fixed-{n}": n for n in FIXED_NS},
        "same_initial_states": True,
        "same_environment_seed": True,
        "same_checkpoint": True,
        "checkpoint_sha256": checkpoint_sha256,
        "same_execution_horizon": True,
        "same_termination_rules": True,
        "prefix_truncation_used": False,
        "closest_fixed_n_to_adaptive": 6,
        "adaptive_dominates_compute_matched_fixed": adaptive_dominates,
        "compute_matched_fixed_dominates_adaptive": fixed_dominates,
        "verdict": verdict,
    }
    (report / "VERIFICATION.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-n", type=int)
    parser.add_argument("--preflight-root", type=Path)
    for n in FIXED_NS:
        parser.add_argument(f"--fixed{n}", type=Path)
    parser.add_argument("--fixed10", type=Path)
    parser.add_argument("--adaptive", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--current-checkpoint", type=Path)
    parser.add_argument("--reference-checkpoint", type=Path)
    args = parser.parse_args()
    if args.preflight_root is not None:
        if args.preflight_n not in FIXED_NS:
            parser.error("--preflight-n must be one of 5,6,7")
        expected = {("libero_goal", 0, 0)}
        _validate_fixed_collection(args.preflight_root, args.preflight_n, expected)
        print(json.dumps({"preflight_verified": True, "n": args.preflight_n}))
        return
    required = [
        args.fixed5, args.fixed6, args.fixed7, args.fixed10, args.adaptive,
        args.report, args.current_checkpoint, args.reference_checkpoint,
    ]
    if any(value is None for value in required):
        parser.error(
            "full verification requires --fixed5/6/7, --fixed10, --adaptive, "
            "--report, --current-checkpoint, and --reference-checkpoint"
        )
    verify(
        {n: getattr(args, f"fixed{n}") for n in FIXED_NS},
        args.fixed10, args.adaptive, args.report,
        args.current_checkpoint, args.reference_checkpoint,
    )


if __name__ == "__main__":
    main()
