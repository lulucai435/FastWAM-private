"""Build the matched Phase-3 Fixed-10 versus adaptive closed-loop report."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


EXPECTED_IDENTITIES = {
    (suite, task_id, episode_id)
    for suite in ("libero_10", "libero_goal", "libero_object", "libero_spatial")
    for task_id in range(3)
    for episode_id in range(3)
}


def _load_episodes(path: Path) -> dict[tuple[str, int, int], dict]:
    result = {}
    for episode_path in sorted(path.glob("*.json")):
        episode = json.loads(episode_path.read_text())
        key = (episode["suite_name"], int(episode["task_id"]), int(episode["episode_id"]))
        if key in result:
            raise ValueError(f"Duplicate episode identity: {key}")
        result[key] = episode
    if set(result) != EXPECTED_IDENTITIES:
        raise ValueError(
            f"Expected the matched 36 episodes; missing={sorted(EXPECTED_IDENTITIES-set(result))}, "
            f"extra={sorted(set(result)-EXPECTED_IDENTITIES)}"
        )
    return result


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _method_row(method: str, episodes: list[dict], nfe_key: str) -> dict:
    plans = [len(episode["replans"]) for episode in episodes]
    planning_nfe = [int(row[nfe_key]) for episode in episodes for row in episode["replans"]]
    episode_nfe = [
        sum(int(row[nfe_key]) for row in episode["replans"])
        for episode in episodes
    ]
    successful_nfe = [value for episode, value in zip(episodes, episode_nfe) if episode["success"]]
    successes = sum(bool(episode["success"]) for episode in episodes)
    return {
        "method": method,
        "episodes": len(episodes),
        "successes": successes,
        "success_rate": successes / len(episodes),
        "planning_calls": len(planning_nfe),
        "mean_nfe_per_planning": float(np.mean(planning_nfe)),
        "median_nfe_per_planning": float(np.median(planning_nfe)),
        "fraction_planning_nfe_lt_10": float(np.mean(np.asarray(planning_nfe) < 10)),
        "mean_plans_per_episode": float(np.mean(plans)),
        "median_plans_per_episode": float(np.median(plans)),
        "mean_total_nfe_per_episode": float(np.mean(episode_nfe)),
        "median_total_nfe_per_episode": float(np.median(episode_nfe)),
        "successful_episode_total_nfe_sum": int(sum(successful_nfe)),
        "mean_total_nfe_successful_episode": float(np.mean(successful_nfe)),
    }


def analyze(baseline_root: Path, adaptive_root: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite Phase-3 report: {output}")
    baseline = _load_episodes(
        baseline_root / "oracle_dynamic_n_audit" / "fixed" / "episodes"
    )
    adaptive = _load_episodes(adaptive_root / "adaptive_closed_loop" / "episodes")
    output.mkdir(parents=True)

    matched = []
    planning = []
    for key in sorted(EXPECTED_IDENTITIES):
        fixed = baseline[key]
        adapt = adaptive[key]
        if fixed["initial_state_hash"] != adapt["initial_state_hash"]:
            raise AssertionError(f"Initial state mismatch for {key}")
        if fixed["seed"] != adapt["seed"]:
            raise AssertionError(f"Environment seed mismatch for {key}")
        if fixed["policy_checkpoint"] != adapt["policy_checkpoint"]:
            raise AssertionError(f"Checkpoint mismatch for {key}")
        if (fixed["action_horizon"], fixed["replan_steps"]) != (
            adapt["action_horizon"], adapt["replan_steps"]
        ):
            raise AssertionError(f"Execution horizon mismatch for {key}")
        fixed_eval = fixed["evaluation_settings"]
        adapt_eval = adapt["evaluation_settings"]
        for fixed_name, adaptive_name in (
            ("num_inference_steps", "baseline_num_inference_steps"),
            ("sigma_shift", "sigma_shift"),
            ("rand_device", "rand_device"),
            ("binarize_gripper", "binarize_gripper"),
            ("num_steps_wait", "num_steps_wait"),
        ):
            if fixed_eval[fixed_name] != adapt_eval[adaptive_name]:
                raise AssertionError(f"Evaluation setting {fixed_name} mismatch for {key}")

        fixed_total = 10 * len(fixed["replans"])
        adaptive_total = sum(int(row["adaptive_nfe"]) for row in adapt["replans"])
        matched.append({
            "task": fixed["task_description"],
            "seed": fixed["seed"],
            "suite": key[0],
            "task_id": key[1],
            "episode_id": key[2],
            "fixed10_success": bool(fixed["success"]),
            "adaptive_success": bool(adapt["success"]),
            "fixed10_num_plans": len(fixed["replans"]),
            "adaptive_num_plans": len(adapt["replans"]),
            "fixed10_total_nfe": fixed_total,
            "adaptive_total_nfe": adaptive_total,
            "initial_state_hash": fixed["initial_state_hash"],
            "matched_outcome": (
                "both_success" if fixed["success"] and adapt["success"]
                else "fixed_only_success" if fixed["success"]
                else "adaptive_only_success" if adapt["success"]
                else "both_failure"
            ),
        })
        for row in adapt["replans"]:
            planning.append({
                "task": adapt["task_description"],
                "seed": adapt["seed"],
                "suite": key[0],
                "task_id": key[1],
                "episode_id": key[2],
                "planning_idx": int(row["control_chunk_index"]),
                "env_step": int(row["env_step"]),
                "adaptive_nfe": int(row["adaptive_nfe"]),
                "episode_success": bool(adapt["success"]),
            })

    fixed_episodes = [baseline[key] for key in sorted(EXPECTED_IDENTITIES)]
    adaptive_episodes = [adaptive[key] for key in sorted(EXPECTED_IDENTITIES)]
    fixed_row = _method_row("Fixed-10", fixed_episodes, "selected_n")
    adaptive_row = _method_row("Adaptive", adaptive_episodes, "adaptive_nfe")

    # Predeclared interpretation gates, fixed before reading Phase-3 outcomes.
    # "Close" means losing at most one of the 36 matched episodes; substantial
    # per-plan reduction means at least 20%; a >10% replan increase is treated as
    # "many more".  Total episode NFE must improve strictly.
    gates = {
        "success_drop_at_most_one_episode": (
            fixed_row["successes"] - adaptive_row["successes"] <= 1
        ),
        "mean_nfe_per_planning_at_most_8": adaptive_row["mean_nfe_per_planning"] <= 8,
        "mean_plans_increase_at_most_10pct": (
            adaptive_row["mean_plans_per_episode"]
            <= 1.10 * fixed_row["mean_plans_per_episode"]
        ),
        "mean_total_episode_nfe_reduced": (
            adaptive_row["mean_total_nfe_per_episode"]
            < fixed_row["mean_total_nfe_per_episode"]
        ),
    }
    worth_continuing = all(gates.values())
    failures = [row for row in matched if row["matched_outcome"] != "both_success"]
    summary = {
        "fixed10": fixed_row,
        "adaptive": adaptive_row,
        "matched_failures": failures,
        "interpretation_gates": gates,
        "worth_continuing": worth_continuing,
        "numerical_calibration_claim": False,
        "controller_unchanged_from_phase2": True,
    }
    _write_csv(output / "method_comparison.csv", [fixed_row, adaptive_row])
    _write_csv(output / "matched_episodes.csv", matched)
    _write_csv(output / "adaptive_planning.csv", planning)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    failure_lines = [
        f"- `{row['suite']}` task {row['task_id']} episode {row['episode_id']} "
        f"(seed {row['seed']}): {row['matched_outcome']}"
        for row in failures
    ] or ["- None."]
    decision = "YES" if worth_continuing else "NO"
    readme = f"""# Fast-WAM Phase 3 — Closed-Loop Adaptive Integration

- Fixed-10 SR: `{fixed_row['successes']}/{fixed_row['episodes']}` = `{fixed_row['success_rate']:.4f}`.
- Adaptive SR: `{adaptive_row['successes']}/{adaptive_row['episodes']}` = `{adaptive_row['success_rate']:.4f}`.
- Adaptive mean NFE/planning: `{adaptive_row['mean_nfe_per_planning']:.3f}`.
- Mean total NFE/episode: Fixed-10 `{fixed_row['mean_total_nfe_per_episode']:.3f}`; Adaptive `{adaptive_row['mean_total_nfe_per_episode']:.3f}`.

## Matched failures

{chr(10).join(failure_lines)}

## Worth continuing?

**{decision}.** This is a closed-loop task-success and compute result only. Phase 2
already showed that the estimator is not numerically calibrated, and no numerical
calibration claim is made here.
"""
    (output / "README.md").write_text(readme)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--adaptive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.baseline, args.adaptive, args.output)


if __name__ == "__main__":
    main()
