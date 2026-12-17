"""Analyze matched Fixed-5/6/7 closed-loop LIBERO baselines."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


FIXED_NS = (5, 6, 7)
EXPECTED_IDENTITIES = {
    (suite, task_id, episode_id)
    for suite in ("libero_10", "libero_goal", "libero_object", "libero_spatial")
    for task_id in range(3)
    for episode_id in range(3)
}


def _episodes(path: Path) -> dict[tuple[str, int, int], dict]:
    rows = {}
    for episode_path in sorted(path.glob("*.json")):
        episode = json.loads(episode_path.read_text())
        key = (episode["suite_name"], int(episode["task_id"]), int(episode["episode_id"]))
        if key in rows:
            raise ValueError(f"Duplicate episode identity: {key}")
        rows[key] = episode
    if set(rows) != EXPECTED_IDENTITIES:
        raise ValueError(
            f"Expected 36 matched episodes; missing={sorted(EXPECTED_IDENTITIES-set(rows))}, "
            f"extra={sorted(set(rows)-EXPECTED_IDENTITIES)}"
        )
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    fields: list[str] = []
    for row in rows:
        fields.extend(key for key in row if key not in fields)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _method_row(method: str, episodes: list[dict], planning_nfe: list[int]) -> dict:
    plans = [len(episode["replans"]) for episode in episodes]
    episode_nfe = [
        sum(planning_nfe_value for planning_nfe_value in planning_nfe[offset:offset + count])
        for offset, count in _offsets(plans)
    ]
    successes = [bool(episode["success"]) for episode in episodes]
    successful_nfe = [value for value, success in zip(episode_nfe, successes) if success]
    return {
        "method": method,
        "episodes": len(episodes),
        "successes": sum(successes),
        "success_rate": float(np.mean(successes)),
        "planning_calls": len(planning_nfe),
        "mean_nfe_per_planning": float(np.mean(planning_nfe)),
        "mean_plans_per_episode": float(np.mean(plans)),
        "median_plans_per_episode": float(np.median(plans)),
        "mean_total_nfe_per_episode": float(np.mean(episode_nfe)),
        "median_total_nfe_per_episode": float(np.median(episode_nfe)),
        "successful_episode_total_nfe_sum": int(sum(successful_nfe)),
        "mean_total_nfe_successful_episode": float(np.mean(successful_nfe)),
    }


def _offsets(counts: list[int]):
    offset = 0
    for count in counts:
        yield offset, count
        offset += count


def _fixed_row(n: int, episodes: list[dict]) -> dict:
    return _method_row(f"Fixed-{n}", episodes, [n for episode in episodes for _ in episode["replans"]])


def _adaptive_row(episodes: list[dict]) -> dict:
    return _method_row(
        "Adaptive", episodes,
        [int(replan["adaptive_nfe"]) for episode in episodes for replan in episode["replans"]],
    )


def _fixed10_row(episodes: list[dict]) -> dict:
    return _method_row("Fixed-10", episodes, [10 for episode in episodes for _ in episode["replans"]])


def _dominates(left: dict, right: dict) -> bool:
    success_not_worse = left["success_rate"] >= right["success_rate"]
    compute_not_worse = left["mean_total_nfe_per_episode"] <= right["mean_total_nfe_per_episode"]
    strictly_better = (
        left["success_rate"] > right["success_rate"]
        or left["mean_total_nfe_per_episode"] < right["mean_total_nfe_per_episode"]
    )
    return success_not_worse and compute_not_worse and strictly_better


def analyze(
    fixed_roots: dict[int, Path], baseline_root: Path, adaptive_root: Path, output: Path
) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite report: {output}")
    fixed = {
        n: _episodes(root / "oracle_dynamic_n_audit" / "fixed" / "episodes")
        for n, root in fixed_roots.items()
    }
    fixed10 = _episodes(baseline_root / "oracle_dynamic_n_audit" / "fixed" / "episodes")
    adaptive = _episodes(adaptive_root / "adaptive_closed_loop" / "episodes")
    output.mkdir(parents=True)

    episode_results: list[dict] = []
    matched: list[dict] = []
    per_task: list[dict] = []
    for key in sorted(EXPECTED_IDENTITIES):
        reference = fixed10[key]
        for n in FIXED_NS:
            episode = fixed[n][key]
            if episode["initial_state_hash"] != reference["initial_state_hash"]:
                raise AssertionError(f"Initial state mismatch for Fixed-{n}, {key}")
            if episode["seed"] != reference["seed"]:
                raise AssertionError(f"Seed mismatch for Fixed-{n}, {key}")
            plans = len(episode["replans"])
            episode_results.append({
                "method": f"Fixed-{n}", "n": n, "task": episode["task_description"],
                "suite": key[0], "task_id": key[1], "episode_id": key[2],
                "seed": episode["seed"], "success": bool(episode["success"]),
                "num_plans": plans, "total_nfe": n * plans,
                "initial_state_hash": episode["initial_state_hash"],
            })
        adaptive_episode = adaptive[key]
        if adaptive_episode["initial_state_hash"] != reference["initial_state_hash"]:
            raise AssertionError(f"Adaptive initial state mismatch for {key}")
        row = {
            "task": reference["task_description"], "suite": key[0], "task_id": key[1],
            "episode_id": key[2], "seed": reference["seed"],
        }
        for n in FIXED_NS:
            episode = fixed[n][key]
            row[f"fixed{n}_success"] = bool(episode["success"])
        row["fixed10_success"] = bool(reference["success"])
        row["adaptive_success"] = bool(adaptive_episode["success"])
        for n in FIXED_NS:
            episode = fixed[n][key]
            row[f"fixed{n}_num_plans"] = len(episode["replans"])
        row["fixed10_num_plans"] = len(reference["replans"])
        row["adaptive_num_plans"] = len(adaptive_episode["replans"])
        for n in FIXED_NS:
            row[f"fixed{n}_total_nfe"] = n * len(fixed[n][key]["replans"])
        row["fixed10_total_nfe"] = 10 * len(reference["replans"])
        row["adaptive_total_nfe"] = sum(
            int(replan["adaptive_nfe"]) for replan in adaptive_episode["replans"]
        )
        matched.append(row)

    for n in FIXED_NS:
        for suite, task_id in sorted({(key[0], key[1]) for key in EXPECTED_IDENTITIES}):
            rows = [fixed[n][(suite, task_id, episode_id)] for episode_id in range(3)]
            per_task.append({
                "method": f"Fixed-{n}", "n": n, "suite": suite, "task_id": task_id,
                "task": rows[0]["task_description"], "successes": sum(bool(row["success"]) for row in rows),
                "episodes": 3, "success_rate": sum(bool(row["success"]) for row in rows) / 3,
            })

    fixed_rows = {
        n: _fixed_row(n, [fixed[n][key] for key in sorted(EXPECTED_IDENTITIES)])
        for n in FIXED_NS
    }
    fixed10_row = _fixed10_row([fixed10[key] for key in sorted(EXPECTED_IDENTITIES)])
    adaptive_row = _adaptive_row([adaptive[key] for key in sorted(EXPECTED_IDENTITIES)])
    compute = [fixed_rows[n] for n in FIXED_NS] + [fixed10_row, adaptive_row]
    closest_n = min(FIXED_NS, key=lambda n: abs(n - adaptive_row["mean_nfe_per_planning"]))
    closest = fixed_rows[closest_n]
    adaptive_dominates = _dominates(adaptive_row, closest)
    fixed_dominates = _dominates(closest, adaptive_row)
    verdict = (
        "Adaptive dominates the compute-matched fixed baseline."
        if adaptive_dominates else
        f"Fixed-{closest_n} dominates Adaptive."
        if fixed_dominates else
        "No clear Pareto dominance between Adaptive and the compute-matched fixed baseline."
    )
    summary = {
        "methods": {row["method"]: row for row in compute},
        "closest_fixed_n_to_adaptive": closest_n,
        "adaptive_vs_compute_matched": {
            "fixed_method": f"Fixed-{closest_n}",
            "adaptive_dominates": adaptive_dominates,
            "fixed_dominates": fixed_dominates,
            "criterion": "Pareto dominance on success rate (higher) and mean total NFE/episode (lower)",
            "verdict": verdict,
        },
    }
    _write_csv(output / "episode_results.csv", episode_results)
    _write_csv(output / "per_task_summary.csv", per_task)
    _write_csv(output / "matched_comparison.csv", matched)
    _write_csv(output / "compute_summary.csv", compute)
    def result(method: str) -> str:
        row = summary["methods"][method]
        return f"{row['successes']}/36 = {row['success_rate']:.4f}"

    table = "\n".join(
        f"| {row['method']} | {row['successes']}/36 | {row['success_rate']:.4f} | "
        f"{row['mean_nfe_per_planning']:.3f} | {row['mean_total_nfe_per_episode']:.3f} |"
        for row in compute
    )
    readme = f"""# Fast-WAM Fixed-N Closed-Loop Baselines

| Method | Success | SR | Mean NFE/planning | Mean total NFE/episode |
|---|---:|---:|---:|---:|
{table}

## Answers

- Fixed-5 SR: `{result('Fixed-5')}`.
- Fixed-6 SR: `{result('Fixed-6')}`.
- Fixed-7 SR: `{result('Fixed-7')}`.
- Closest fixed-N to Adaptive in per-planning compute: `Fixed-{closest_n}` """ \
        f"(`{closest['mean_nfe_per_planning']:.3f}` vs `{adaptive_row['mean_nfe_per_planning']:.3f}`).\n" \
        f"- Does Adaptive outperform the compute-matched fixed baseline? **{verdict}**\n\n" \
        "The comparison uses the predeclared Pareto criterion above. No Adaptive or fixed-N " \
        "setting was tuned after observing outcomes.\n"
    (output / "README.md").write_text(readme)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for n in FIXED_NS:
        parser.add_argument(f"--fixed{n}", type=Path, required=True)
    parser.add_argument("--fixed10", type=Path, required=True)
    parser.add_argument("--adaptive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze({n: getattr(args, f"fixed{n}") for n in FIXED_NS}, args.fixed10, args.adaptive, args.output)


if __name__ == "__main__":
    main()
