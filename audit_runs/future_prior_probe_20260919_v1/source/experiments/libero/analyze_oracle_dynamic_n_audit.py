"""Independently verify and report the Fast-WAM oracle dynamic-N closed-loop audit."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


DELTAS = (0.005, 0.01, 0.02, 0.04)


def _episodes(root: Path, mode: str) -> list[dict[str, Any]]:
    paths = sorted((root / "oracle_dynamic_n_audit" / mode / "episodes").glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No {mode} episodes under {root}")
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def _key(ep: dict[str, Any]) -> tuple[str, int, int]:
    return ep["suite_name"], int(ep["task_id"]), int(ep["episode_id"])


def _rmse(a, b) -> float:
    difference = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.sqrt(np.mean(difference * difference)))


def _mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _success_rows(episodes: list[dict[str, Any]], method: str) -> list[dict[str, Any]]:
    rows = []
    scopes = [("global", "global", episodes)]
    for suite in sorted({ep["suite_name"] for ep in episodes}):
        scopes.append(("suite", suite, [ep for ep in episodes if ep["suite_name"] == suite]))
    for suite, task in sorted({(ep["suite_name"], int(ep["task_id"])) for ep in episodes}):
        scopes.append(("task", f"{suite}/task{task}", [ep for ep in episodes if ep["suite_name"] == suite and int(ep["task_id"]) == task]))
    for level, scope, group in scopes:
        successes = sum(bool(ep["success"]) for ep in group)
        rows.append({"method": method, "level": level, "scope": scope, "successes": successes,
                     "episodes": len(group), "success_rate": successes / len(group)})
    return rows


def analyze(baseline_root: Path, oracle_root: Path, output: Path) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    baseline = _episodes(baseline_root, "fixed")
    oracle = _episodes(oracle_root, "oracle")
    primary_deltas = {float(replan["sweep"]["oracle_delta"]) for ep in oracle for replan in ep["replans"]
                      if replan["sweep"] is not None}
    if len(primary_deltas) != 1:
        raise AssertionError("Expected a single primary delta across oracle episodes.")
    primary_delta = primary_deltas.pop()
    delta_label = f"{primary_delta:g}".removeprefix("0")
    oracle_method = f"Oracle N*, delta={delta_label}"
    baseline_map, oracle_map = {_key(ep): ep for ep in baseline}, {_key(ep): ep for ep in oracle}
    if set(baseline_map) != set(oracle_map):
        raise AssertionError("Baseline/oracle episode identities differ.")

    for key in baseline_map:
        left, right = baseline_map[key], oracle_map[key]
        for field in ("initial_state_hash", "seed", "source_commit", "policy_checkpoint", "evaluation_settings", "action_horizon", "replan_steps"):
            if left[field] != right[field]:
                raise AssertionError(f"Matched setting differs for {key}: {field}")
        if left["mode"] != "fixed" or right["mode"] != "oracle":
            raise AssertionError("Unexpected rollout mode.")

    state_rows, sensitivity_rows, episode_compute = [], [], []
    max_logged_error_drift = 0.0
    for ep in oracle:
        selected_values = []
        for replan in ep["replans"]:
            sweep = replan["sweep"]
            if sweep is None or len(sweep["candidates"]) != 10:
                raise AssertionError(f"Incomplete sweep: {_key(ep)} chunk {replan['control_chunk_index']}")
            reference = np.asarray(replan["reference"]["normalized_action"], dtype=np.float64)
            errors = []
            for candidate in sweep["candidates"]:
                nfe = int(candidate["nfe"])
                action = np.asarray(candidate["normalized_action"], dtype=np.float64)
                prefix = int(sweep["executed_prefix"])
                values = {
                    "full_rmse": _rmse(action, reference),
                    "executed_prefix_rmse": _rmse(action[:prefix], reference[:prefix]),
                    "arm_rmse": _rmse(action[:, :-1], reference[:, :-1]),
                    "executed_prefix_arm_rmse": _rmse(action[:prefix, :-1], reference[:prefix, :-1]),
                    "gripper_mae": _mae(action[:, -1], reference[:, -1]),
                    "executed_prefix_gripper_mae": _mae(action[:prefix, -1], reference[:prefix, -1]),
                }
                max_logged_error_drift = max(max_logged_error_drift, *(abs(values[name] - float(candidate[name])) for name in values))
                sampling = candidate["sampling"]
                if sampling["actual_nfe"] != nfe or len(sampling["timesteps"]) != nfe:
                    raise AssertionError("Candidate NFE/schedule mismatch.")
                if (abs(float(sampling["timesteps"][0]) - 1000.0) > 1e-3
                        or any(float(delta) >= 0 for delta in sampling["deltas"])
                        or abs(sum(sampling["deltas"]) + 1.0) > 2e-3):
                    raise AssertionError("Candidate is not a proper sigma=1 to 0 sampler.")
                errors.append(values["full_rmse"])
                state_rows.append({
                    "suite": ep["suite_name"], "task_id": ep["task_id"], "episode_id": ep["episode_id"],
                    "chunk": replan["control_chunk_index"], "env_step": replan["env_step"], "success": ep["success"],
                    "selected_n": replan["selected_n"], "nfe": nfe, **values,
                })
            if errors[-1] != 0.0:
                raise AssertionError("N=10 reference error is not zero.")
            expected = next(n for n, error in enumerate(errors, 1) if error < float(sweep["oracle_delta"]))
            if expected != int(replan["selected_n"]):
                raise AssertionError("Stored oracle decision is inconsistent with raw actions.")
            selected = np.asarray(replan["selected_execution_action"], dtype=np.float64)
            executed = np.asarray(replan["executed_actions"], dtype=np.float64)
            if _rmse(executed, selected[:len(executed)]) != 0.0:
                raise AssertionError("Environment actions differ from the selected oracle prefix.")
            selected_values.append(expected)
            for delta in DELTAS:
                label = next(n for n, error in enumerate(errors, 1) if error < delta)
                sensitivity_rows.append({"suite": ep["suite_name"], "task_id": ep["task_id"],
                    "episode_id": ep["episode_id"], "chunk": replan["control_chunk_index"],
                    "delta": delta, "offline_nstar": label})
        total = int(sum(selected_values))
        count = len(selected_values)
        episode_compute.append({"suite": ep["suite_name"], "task_id": ep["task_id"],
            "episode_id": ep["episode_id"], "success": ep["success"], "control_cycles": count,
            "mean_selected_n": total / count, "oracle_effective_nfe": total,
            "fixed_nfe": 10 * count, "theoretical_nfe_reduction": 1 - total / (10 * count)})

    for ep in baseline:
        for replan in ep["replans"]:
            if replan["sweep"] is not None or int(replan["selected_n"]) != 10:
                raise AssertionError("Fixed baseline contains an oracle intervention.")
            selected = np.asarray(replan["selected_execution_action"], dtype=np.float64)
            executed = np.asarray(replan["executed_actions"], dtype=np.float64)
            if _rmse(executed, selected[:len(executed)]) != 0.0:
                raise AssertionError("Baseline environment action mismatch.")
            sampling = replan["reference"]["sampling"]
            if sampling["actual_nfe"] != 10 or len(sampling["timesteps"]) != 10:
                raise AssertionError("Baseline is not fixed N=10.")
            if (abs(float(sampling["timesteps"][0]) - 1000.0) > 1e-3
                    or any(float(delta) >= 0 for delta in sampling["deltas"])
                    or abs(sum(sampling["deltas"]) + 1.0) > 2e-3):
                raise AssertionError("Baseline sampler does not span sigma=1 to 0.")

    success = _success_rows(baseline, "Fixed N=10") + _success_rows(oracle, oracle_method)
    selected = np.asarray([row["selected_n"] for row in state_rows if row["nfe"] == 1], dtype=np.int64)
    distribution = {str(n): int(np.sum(selected == n)) for n in range(1, 11)}
    stats = {"mean": float(selected.mean()), "median": float(np.median(selected)),
             "p25": float(np.percentile(selected, 25)), "p75": float(np.percentile(selected, 75)),
             "min": int(selected.min()), "max": int(selected.max()), "count": int(selected.size),
             "distribution": distribution}

    _write_csv(output / "closed_loop_success.csv", success)
    _write_csv(output / "per_state_error_curves.csv", state_rows)
    _write_csv(output / "alternative_delta_offline.csv", sensitivity_rows)
    _write_csv(output / "episode_compute.csv", episode_compute)
    sensitivity_summary = []
    for delta in DELTAS:
        values = np.asarray([row["offline_nstar"] for row in sensitivity_rows if row["delta"] == delta])
        counts = Counter(int(value) for value in values)
        sensitivity_summary.append({"delta": delta, "states": len(values), "mean": float(values.mean()),
            "median": float(np.median(values)), "p25": float(np.percentile(values, 25)),
            "p75": float(np.percentile(values, 75)), **{f"n{n}_count": counts[n] for n in range(1, 11)}})
    _write_csv(output / "alternative_delta_summary.csv", sensitivity_summary)

    plt.figure(figsize=(8, 4.5))
    plt.bar(range(1, 11), [distribution[str(n)] for n in range(1, 11)])
    plt.xticks(range(1, 11)); plt.xlabel("selected proper N"); plt.ylabel("control states")
    plt.title(f"Oracle N* distribution (delta={delta_label})"); plt.tight_layout()
    plt.savefig(output / "oracle_n_distribution.png", dpi=180); plt.close()

    grouped = defaultdict(list)
    for row in state_rows:
        grouped[int(row["nfe"])].append(float(row["full_rmse"]))
    x = np.arange(1, 11)
    means = np.array([np.mean(grouped[n]) for n in x])
    p25 = np.array([np.percentile(grouped[n], 25) for n in x])
    p75 = np.array([np.percentile(grouped[n], 75) for n in x])
    plt.figure(figsize=(8, 4.5)); plt.plot(x, means, marker="o", label="mean")
    plt.fill_between(x, p25, p75, alpha=.25, label="P25-P75"); plt.axhline(primary_delta, color="red", ls="--", label=f"delta={delta_label}")
    plt.xticks(x); plt.xlabel("proper N"); plt.ylabel("full-horizon normalized RMSE")
    plt.title("Aggregate proper-N error curve"); plt.legend(); plt.tight_layout()
    plt.savefig(output / "aggregate_error_curve.png", dpi=180); plt.close()

    state_curves = defaultdict(list)
    for row in state_rows:
        identity = (row["suite"], row["task_id"], row["episode_id"], row["chunk"], row["selected_n"])
        state_curves[identity].append((row["nfe"], row["full_rmse"]))
    ordered = sorted(state_curves, key=lambda item: (item[-1], item))
    example_indices = sorted(set((0, len(ordered) // 2, len(ordered) - 1)))
    plt.figure(figsize=(8, 4.5))
    for index in example_indices:
        identity = ordered[index]
        curve = sorted(state_curves[identity])
        plt.plot([item[0] for item in curve], [item[1] for item in curve], marker="o",
                 label=f"{identity[0]}/t{identity[1]}/e{identity[2]}/c{identity[3]} (N*={identity[4]})")
    plt.axhline(primary_delta, color="red", ls="--", label=f"delta={delta_label}"); plt.xticks(range(1, 11))
    plt.xlabel("proper N"); plt.ylabel("full-horizon normalized RMSE")
    plt.title("Representative state error curves"); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(output / "representative_state_error_curves.png", dpi=180); plt.close()

    plt.figure(figsize=(10, 6))
    chosen = []
    for suite in sorted({ep["suite_name"] for ep in oracle}):
        chosen.append(next(ep for ep in oracle if ep["suite_name"] == suite))
    for ep in chosen:
        values = [int(row["selected_n"]) for row in ep["replans"]]
        plt.plot(range(len(values)), values, marker="o", label=f"{ep['suite_name']}/task{ep['task_id']}/ep{ep['episode_id']}")
    plt.yticks(range(1, 11)); plt.xlabel("control cycle"); plt.ylabel("selected N*")
    plt.title("Representative oracle trajectories"); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(output / "trajectory_nstar.png", dpi=180); plt.close()

    global_success = {row["method"]: row for row in success if row["level"] == "global"}
    summary = {
        "primary_delta": primary_delta,
        "matched_episodes": len(oracle), "tasks": len({(ep['suite_name'], ep['task_id']) for ep in oracle}),
        "suites": len({ep['suite_name'] for ep in oracle}), "control_states": int(selected.size),
        "success": global_success, "nstar": stats,
        "global_theoretical_nfe_reduction": 1 - float(selected.sum()) / float(10 * selected.size),
        "max_logged_error_recompute_drift": max_logged_error_drift,
        "alternative_delta_summary": sensitivity_summary,
        "alternative_delta_is_offline_only": True,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fixed, dynamic = global_success["Fixed N=10"], global_success[oracle_method]
    lines = ["# Fast-WAM Oracle Dynamic-N Closed-Loop Audit", "",
        "## Primary closed-loop result", "",
        "| Method | Successes | Episodes | Success rate |", "|---|---:|---:|---:|",
        f"| Fixed N=10 | {fixed['successes']} | {fixed['episodes']} | {fixed['success_rate']:.4f} |",
        f"| {oracle_method} | {dynamic['successes']} | {dynamic['episodes']} | {dynamic['success_rate']:.4f} |", "",
        "Per-task and per-suite rows are in `closed_loop_success.csv`.", "", "## Selected N and theoretical compute", "",
        f"States={stats['count']}; mean={stats['mean']:.3f}; median={stats['median']:.3f}; P25/P75={stats['p25']:.3f}/{stats['p75']:.3f}; min/max={stats['min']}/{stats['max']}.", "",
        f"Theoretical Action-DiT NFE reduction: {summary['global_theoretical_nfe_reduction']:.2%}.", "",
        "The oracle sweep overhead is excluded; this is not a wall-clock speedup claim.", "", "## Artifacts", "",
        "- `per_state_error_curves.csv`: independently recomputed full/prefix/arm/gripper errors for all N=1..10.",
        f"- `alternative_delta_offline.csv` and `alternative_delta_summary.csv`: labels/distributions at .005/.01/.02/.04 for states visited by the delta={delta_label} rollout only.",
        "- `episode_compute.csv`: trajectory-wise selected NFE and theoretical reduction.",
        "- `oracle_n_distribution.png`, `trajectory_nstar.png`, `aggregate_error_curve.png`, `representative_state_error_curves.png`.", "",
        "Alternative-delta labels are descriptive only; closed-loop success at another delta requires a new rollout."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.baseline, args.oracle, args.output)


if __name__ == "__main__":
    main()
