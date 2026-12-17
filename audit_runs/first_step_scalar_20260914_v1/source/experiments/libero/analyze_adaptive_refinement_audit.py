"""Analyze Fast-WAM feasibility-audit episode records and render A/B/C outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _rmse(a: np.ndarray, b: np.ndarray, dims: slice | None = None) -> float:
    if dims is not None:
        a, b = a[..., dims], b[..., dims]
    return float(np.sqrt(np.mean(np.square(a - b))))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(np.mean(values)) if values else math.nan


def _episode_label(episode: dict[str, Any]) -> str:
    return (
        f"{episode['suite_name']}/task{episode['task_id']}/"
        f"ep{episode['episode_id']}"
    )


def _representative_episodes(labels: Iterable[str], limit: int = 8) -> list[str]:
    """Round-robin tasks so a lexical cutoff cannot hide an entire suite."""
    groups: dict[str, list[str]] = defaultdict(list)
    for label in sorted(labels):
        groups[label.rsplit("/ep", 1)[0]].append(label)
    selected = []
    while len(selected) < limit and any(groups.values()):
        for group in groups.values():
            if group and len(selected) < limit:
                selected.append(group.pop(0))
    return selected


def _paired_warm_rows(rows: list[dict]) -> tuple[list[dict], int]:
    """Use identical control states for every cold and warm convergence curve."""
    by_configuration: dict[tuple, set[tuple]] = defaultdict(set)
    for row in rows:
        config = (row["kind"], row["start_sigma"], row["requested_nfe"])
        by_configuration[config].add((row["episode"], row["control_chunk_index"]))
    if not by_configuration or not any(row["kind"] == "warm" for row in rows):
        return [], 0
    common_states = set.intersection(*by_configuration.values())
    return [
        row for row in rows
        if (row["episode"], row["control_chunk_index"]) in common_states
    ], len(common_states)


def _load_episodes(root: Path) -> list[dict[str, Any]]:
    paths = sorted((root / "adaptive_refinement_audit" / "episodes").glob("*.json"))
    if not paths:
        paths = sorted(root.glob("*.json"))
    episodes = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if not episodes:
        raise FileNotFoundError(f"No audit episode JSON files found under {root}")
    versions = {episode.get("schema_version") for episode in episodes}
    if versions != {1}:
        raise ValueError(f"Unsupported or mixed audit schema versions: {versions}")
    return episodes


def _collect_a(episodes: list[dict[str, Any]]) -> tuple[list[dict], dict[int, dict[str, list[float]]]]:
    transitions: list[dict[str, Any]] = []
    offsets: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: {"all": [], "arm": [], "gripper": []}
    )
    for episode in episodes:
        replans = episode["replans"]
        for current_index in range(1, len(replans)):
            previous = replans[current_index - 1]
            current = replans[current_index]
            executed = int(previous["num_actions_executed"])
            previous_full = np.asarray(previous["baseline"]["normalized_action"], dtype=np.float32)
            current_full = np.asarray(current["baseline"]["normalized_action"], dtype=np.float32)
            overlap = min(previous_full.shape[0] - executed, current_full.shape[0])
            if overlap <= 0:
                continue
            old_tail = previous_full[executed : executed + overlap]
            new_head = current_full[:overlap]
            for offset in range(overlap):
                offsets[offset]["all"].append(_rmse(old_tail[offset], new_head[offset]))
                offsets[offset]["arm"].append(_rmse(old_tail[offset], new_head[offset], slice(0, -1)))
                offsets[offset]["gripper"].append(
                    float(abs(old_tail[offset, -1] - new_head[offset, -1]))
                )
            row = {
                "episode": _episode_label(episode),
                "suite_name": episode["suite_name"],
                "task_id": episode["task_id"],
                "episode_id": episode["episode_id"],
                "success": episode["success"],
                "control_chunk_index": current["control_chunk_index"],
                "env_step": current["env_step"],
                "executed_previous": executed,
                "overlap": overlap,
                "tail_rmse": _rmse(old_tail, new_head),
                "tail_arm_rmse": _rmse(old_tail, new_head, slice(0, -1)),
                "tail_gripper_mae": float(np.mean(np.abs(old_tail[:, -1] - new_head[:, -1]))),
            }
            for prefix in (1, 2, 4, 8, 16, 32):
                if prefix <= overlap:
                    row[f"prefix_{prefix}_rmse"] = _rmse(old_tail[:prefix], new_head[:prefix])
            transitions.append(row)
    return transitions, offsets


def _collect_oracles(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode in episodes:
        for replan in episode["replans"]:
            oracle = replan.get("oracle")
            if not oracle:
                continue
            baseline = np.asarray(replan["baseline"]["normalized_action"], dtype=np.float32)
            overlap = int((oracle.get("warm_prior") or {}).get("overlap", baseline.shape[0]))
            common = {
                "episode": _episode_label(episode),
                "suite_name": episode["suite_name"],
                "task_id": episode["task_id"],
                "episode_id": episode["episode_id"],
                "success": episode["success"],
                "control_chunk_index": replan["control_chunk_index"],
                "env_step": replan["env_step"],
                "overlap": overlap,
            }
            for sample in oracle["cold"]:
                action = np.asarray(sample["normalized_action"], dtype=np.float32)
                rows.append(
                    {
                        **common,
                        "kind": "cold",
                        "start_sigma": 1.0,
                        "requested_nfe": int(sample["nfe"]),
                        "actual_nfe": int(sample["actual_nfe"]),
                        "full_rmse": _rmse(action, baseline),
                        "overlap_rmse": _rmse(action[:overlap], baseline[:overlap]),
                        "arm_overlap_rmse": _rmse(
                            action[:overlap], baseline[:overlap], slice(0, -1)
                        ),
                        "gripper_overlap_mae": float(
                            np.mean(np.abs(action[:overlap, -1] - baseline[:overlap, -1]))
                        ),
                    }
                )
            for sample in oracle["warm"]:
                action = np.asarray(sample["normalized_action"], dtype=np.float32)
                rows.append(
                    {
                        **common,
                        "kind": "warm",
                        "start_sigma": float(sample["start_sigma"]),
                        "requested_nfe": int(sample["requested_nfe"]),
                        "actual_nfe": int(sample["actual_nfe"]),
                        "full_rmse": _rmse(action, baseline),
                        "overlap_rmse": _rmse(action[:overlap], baseline[:overlap]),
                        "arm_overlap_rmse": _rmse(
                            action[:overlap], baseline[:overlap], slice(0, -1)
                        ),
                        "gripper_overlap_mae": float(
                            np.mean(np.abs(action[:overlap, -1] - baseline[:overlap, -1]))
                        ),
                    }
                )
    return rows


def _group_mean(rows: list[dict], keys: tuple[str, ...], value: str) -> dict[tuple, float]:
    grouped: dict[tuple, list[float]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(float(row[value]))
    return {key: _mean(values) for key, values in grouped.items()}


def _warm_grid_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cold = {
        (row["episode"], row["control_chunk_index"], row["requested_nfe"]): row
        for row in rows
        if row["kind"] == "cold"
    }
    grouped: dict[tuple[float, int], list[tuple[dict, dict]]] = defaultdict(list)
    for row in rows:
        if row["kind"] != "warm":
            continue
        key = (row["episode"], row["control_chunk_index"], row["requested_nfe"])
        if key in cold:
            grouped[(row["start_sigma"], row["requested_nfe"])].append((cold[key], row))
    result = []
    for (sigma, nfe), pairs in sorted(grouped.items()):
        cold_overlap = np.asarray([pair[0]["overlap_rmse"] for pair in pairs])
        warm_overlap = np.asarray([pair[1]["overlap_rmse"] for pair in pairs])
        cold_full = np.asarray([pair[0]["full_rmse"] for pair in pairs])
        warm_full = np.asarray([pair[1]["full_rmse"] for pair in pairs])
        overlap_benefit = cold_overlap - warm_overlap
        result.append(
            {
                "start_sigma": sigma,
                "requested_nfe": nfe,
                "actual_nfe": pairs[0][1]["actual_nfe"],
                "paired_states": len(pairs),
                "cold_overlap_rmse": float(cold_overlap.mean()),
                "warm_overlap_rmse": float(warm_overlap.mean()),
                "overlap_relative_reduction": (
                    float(overlap_benefit.mean() / cold_overlap.mean())
                    if cold_overlap.mean()
                    else None
                ),
                "warm_win_rate": float(np.mean(overlap_benefit > 0.0)),
                "median_overlap_benefit": float(np.median(overlap_benefit)),
                "cold_full_rmse": float(cold_full.mean()),
                "warm_full_rmse": float(warm_full.mean()),
            }
        )
    return result


def _nstar_sensitivity(
    rows: list[dict[str, Any]], tolerances: Iterable[float]
) -> list[dict[str, Any]]:
    result = []
    nfes = sorted({int(row["actual_nfe"]) for row in rows if row["kind"] == "cold"})
    for tolerance in sorted(set(tolerances)):
        values = [row["required_nfe"] for row in _cold_nstar(rows, tolerance)]
        item = {
            "tolerance": tolerance,
            "states": len(values),
            "min": min(values) if values else None,
            "p25": float(np.percentile(values, 25)) if values else None,
            "median": float(np.median(values)) if values else None,
            "p75": float(np.percentile(values, 75)) if values else None,
            "max": max(values) if values else None,
            "iqr": (
                float(np.percentile(values, 75) - np.percentile(values, 25))
                if values
                else None
            ),
        }
        item.update({f"nfe_{nfe}_count": values.count(nfe) for nfe in nfes})
        result.append(item)
    return result


def _plot_a(output: Path, episodes: list[dict], transitions: list[dict], offsets) -> None:
    offset_ids = sorted(offsets)
    fig, axis = plt.subplots(figsize=(7, 4))
    for metric, label in (
        ("all", "all-action RMSE"),
        ("arm", "arm RMSE"),
        ("gripper", "gripper absolute error"),
    ):
        means = [_mean(offsets[index][metric]) for index in offset_ids]
        axis.plot(offset_ids, means, marker="o", markersize=3, label=label)
    axis.set(xlabel="future offset j", ylabel="normalized error", title="A1: old tail vs next plan")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / "A1_error_vs_future_offset.png", dpi=180)
    plt.close(fig)

    successful = { _episode_label(ep) for ep in episodes if ep.get("success") }
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in transitions:
        if row["episode"] in successful:
            grouped[row["episode"]].append(row)
    fig, axis = plt.subplots(figsize=(8, 4.5))
    for label in _representative_episodes(grouped):
        rows = sorted(grouped[label], key=lambda row: row["control_chunk_index"])
        axis.plot(
            [row["control_chunk_index"] for row in rows],
            [row["tail_rmse"] for row in rows],
            marker="o",
            markersize=2,
            label=label,
        )
    axis.set(xlabel="control chunk", ylabel="tail RMSE", title="A2: tail divergence on successful trajectories")
    axis.grid(alpha=0.25)
    if grouped:
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "A2_tail_divergence_trajectories.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(6, 4))
    axis.hist([row["tail_rmse"] for row in transitions], bins=30)
    axis.set(xlabel="tail RMSE", ylabel="transitions", title="A3: tail-divergence distribution")
    fig.tight_layout()
    fig.savefig(output / "A3_tail_divergence_distribution.png", dpi=180)
    plt.close(fig)


def _plot_b(output: Path, rows: list[dict], selected_nfe: int, selected_sigma: float, tolerance: float) -> None:
    rows, paired_state_count = _paired_warm_rows(rows)
    if not rows:
        raise ValueError("B plots require control states shared by every cold/warm setting.")
    warm_rows = [row for row in rows if row["kind"] == "warm"]
    cold_rows = [row for row in rows if row["kind"] == "cold"]
    means = _group_mean(rows, ("kind", "start_sigma", "requested_nfe"), "overlap_rmse")
    full_means = _group_mean(rows, ("kind", "start_sigma", "requested_nfe"), "full_rmse")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    cold_n = sorted({row["requested_nfe"] for row in cold_rows})
    for axis, metric_means, region in zip(axes, (means, full_means), ("overlap", "full horizon")):
        axis.plot(cold_n, [metric_means[("cold", 1.0, n)] for n in cold_n], marker="o", label="cold")
        for sigma in sorted({row["start_sigma"] for row in warm_rows}):
            n_values = sorted({row["requested_nfe"] for row in warm_rows if row["start_sigma"] == sigma})
            if sigma == 0.0:
                axis.scatter([0], [metric_means[("warm", sigma, n_values[0])]],
                             marker="x", label="direct reuse (0 NFE)")
                continue
            axis.plot(
                n_values,
                [metric_means[("warm", sigma, n)] for n in n_values],
                marker="o",
                label=f"warm sigma={sigma:g}",
            )
        axis.set(xlabel="actual NFE", ylabel="RMSE to full baseline", title=region)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7)
    fig.suptitle(f"B1: warm vs cold on the same {paired_state_count} states")
    fig.tight_layout()
    fig.savefig(output / "B1_warm_vs_cold_convergence.png", dpi=180)
    plt.close(fig)

    sigmas = sorted({row["start_sigma"] for row in warm_rows})
    nfes = sorted({row["requested_nfe"] for row in warm_rows})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, metric_means, region in zip(axes, (means, full_means), ("overlap", "full horizon")):
        matrix = np.array([[metric_means.get(("warm", sigma, n), np.nan) for n in nfes] for sigma in sigmas])
        plot_image = axis.imshow(matrix, aspect="auto", origin="lower")
        axis.set_xticks(range(len(nfes)), labels=nfes)
        axis.set_yticks(range(len(sigmas)), labels=[f"{sigma:g}" for sigma in sigmas])
        axis.set(xlabel="requested NFE (sigma=0 always costs 0)", ylabel="start sigma", title=region)
        for row_index in range(len(sigmas)):
            for col_index in range(len(nfes)):
                value = matrix[row_index, col_index]
                if np.isfinite(value):
                    color = "white" if plot_image.norm(value) < 0.5 else "black"
                    axis.text(col_index, row_index, f"{value:.3f}", ha="center", va="center", fontsize=8, color=color)
        fig.colorbar(plot_image, ax=axis)
    fig.suptitle(f"B2: mean RMSE on the same {paired_state_count} states")
    fig.tight_layout()
    fig.savefig(output / "B2_warm_grid_heatmap.png", dpi=180)
    plt.close(fig)

    keyed = defaultdict(dict)
    for row in rows:
        if row["requested_nfe"] == selected_nfe:
            key = (row["episode"], row["control_chunk_index"])
            keyed[key][(row["kind"], row["start_sigma"])] = row["overlap_rmse"]
    benefit_by_episode: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for (episode, chunk), values in keyed.items():
        cold = values.get(("cold", 1.0))
        warm = values.get(("warm", selected_sigma))
        if cold is not None and warm is not None:
            benefit_by_episode[episode].append((chunk, cold - warm))
    fig, axis = plt.subplots(figsize=(8, 4.5))
    for episode in _representative_episodes(benefit_by_episode):
        points = sorted(benefit_by_episode[episode])
        axis.plot(*zip(*points), marker="o", markersize=2, label=episode)
    axis.axhline(0, color="black", linewidth=1)
    axis.set(
        xlabel="control chunk",
        ylabel="cold RMSE - warm RMSE",
        title=f"B3: warm-start benefit (N={selected_nfe}, sigma={selected_sigma:g})",
    )
    axis.grid(alpha=0.25)
    if benefit_by_episode:
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "B3_warm_benefit_trajectories.png", dpi=180)
    plt.close(fig)

    required: dict[str, list[int]] = {"cold": [], "warm": []}
    per_state: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        per_state[(row["episode"], row["control_chunk_index"])].append(row)
    for state_rows in per_state.values():
        has_selected_warm = any(
            row["kind"] == "warm" and row["start_sigma"] == selected_sigma
            for row in state_rows
        )
        if not has_selected_warm:
            continue
        for kind in ("cold", "warm"):
            candidates = [
                row
                for row in state_rows
                if row["kind"] == kind
                and (kind == "cold" or row["start_sigma"] == selected_sigma)
                and row["overlap_rmse"] < tolerance
            ]
            if candidates:
                required[kind].append(min(row["actual_nfe"] for row in candidates))
    fig, axis = plt.subplots(figsize=(6, 4))
    labels = [kind for kind in ("cold", "warm") if required[kind]]
    axis.boxplot(
        [required[kind] for kind in labels],
        tick_labels=[f"{kind}\n{len(required[kind])}/{paired_state_count} reached tolerance" for kind in labels],
    )
    axis.set(ylabel="minimum actual NFE (reached states)", title=f"B4: required refinement (RMSE < {tolerance:g})")
    fig.tight_layout()
    fig.savefig(output / "B4_required_refinement.png", dpi=180)
    plt.close(fig)


def _cold_nstar(rows: list[dict], tolerance: float) -> list[dict[str, Any]]:
    per_state: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if row["kind"] == "cold":
            per_state[(row["episode"], row["control_chunk_index"])].append(row)
    result = []
    for (episode, chunk), state_rows in per_state.items():
        candidates = [row for row in state_rows if row["full_rmse"] < tolerance]
        if not candidates:
            continue
        template = state_rows[0]
        result.append(
            {
                "episode": episode,
                "suite_name": template["suite_name"],
                "task_id": template["task_id"],
                "episode_id": template["episode_id"],
                "control_chunk_index": chunk,
                "tolerance": tolerance,
                "required_nfe": min(row["actual_nfe"] for row in candidates),
            }
        )
    return result


def _plot_c(output: Path, rows: list[dict], nstar_rows: list[dict], tolerance: float) -> None:
    cold = [row for row in rows if row["kind"] == "cold"]
    per_state: dict[tuple, list[dict]] = defaultdict(list)
    for row in cold:
        per_state[(row["episode"], row["control_chunk_index"])].append(row)
    star_lookup = {(row["episode"], row["control_chunk_index"]): row["required_nfe"] for row in nstar_rows}
    ordered = sorted(per_state, key=lambda key: star_lookup.get(key, 10**9))
    representative = ordered[:3] + ordered[-3:] if len(ordered) > 6 else ordered
    fig, axis = plt.subplots(figsize=(7, 4))
    for key in representative:
        state_rows = sorted(per_state[key], key=lambda row: row["requested_nfe"])
        axis.plot(
            [row["requested_nfe"] for row in state_rows],
            [row["full_rmse"] for row in state_rows],
            marker="o",
            markersize=2,
            label=f"{key[0]} c{key[1]}",
        )
    axis.axhline(tolerance, color="black", linestyle="--", linewidth=1)
    axis.set(xlabel="NFE", ylabel="full-horizon RMSE", title="C1: representative cold-start convergence")
    axis.grid(alpha=0.25)
    if representative:
        axis.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(output / "C1_nfe_convergence_curves.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(6, 4))
    values = [row["required_nfe"] for row in nstar_rows]
    if values:
        bins = np.arange(min(values) - 0.5, max(values) + 1.5, 1)
        axis.hist(values, bins=bins, rwidth=0.85)
    axis.set(xlabel="oracle required NFE", ylabel="control states", title=f"C2: N* distribution (RMSE < {tolerance:g})")
    fig.tight_layout()
    fig.savefig(output / "C2_required_nfe_distribution.png", dpi=180)
    plt.close(fig)

    by_episode: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for row in nstar_rows:
        by_episode[row["episode"]].append((row["control_chunk_index"], row["required_nfe"]))
    fig, axis = plt.subplots(figsize=(8, 4.5))
    for episode in _representative_episodes(by_episode):
        points = sorted(by_episode[episode])
        axis.plot(*zip(*points), marker="o", markersize=2, label=episode)
    axis.set(xlabel="control chunk", ylabel="oracle required NFE", title="C3: required NFE along trajectories")
    axis.grid(alpha=0.25)
    if by_episode:
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "C3_required_nfe_trajectories.png", dpi=180)
    plt.close(fig)


def analyze(args: argparse.Namespace) -> dict[str, Any]:
    episodes = _load_episodes(args.input)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    transitions, offsets = _collect_a(episodes)
    oracle_rows = _collect_oracles(episodes)
    if not transitions:
        raise ValueError("No valid consecutive replanning transitions were recorded.")
    if not oracle_rows:
        raise ValueError("No oracle samples were recorded.")

    offset_rows = [
        {
            "offset": offset,
            "count": len(values["all"]),
            "mean_all_rmse": _mean(values["all"]),
            "mean_arm_rmse": _mean(values["arm"]),
            "mean_gripper_mae": _mean(values["gripper"]),
        }
        for offset, values in sorted(offsets.items())
    ]
    nstar_rows = _cold_nstar(oracle_rows, args.tolerance)
    warm_grid_rows = _warm_grid_summary(oracle_rows)
    sensitivity_rows = _nstar_sensitivity(
        oracle_rows, (0.005, 0.01, 0.02, 0.05, args.tolerance)
    )
    _write_csv(output / "A_transitions.csv", transitions)
    _write_csv(output / "A_offset_summary.csv", offset_rows)
    _write_csv(output / "BC_oracle_metrics.csv", oracle_rows)
    _write_csv(output / "B_grid_summary.csv", warm_grid_rows)
    _write_csv(output / "C_required_nfe.csv", nstar_rows)
    _write_csv(output / "C_tolerance_sensitivity.csv", sensitivity_rows)
    _plot_a(output, episodes, transitions, offsets)
    _plot_b(output, oracle_rows, args.selected_nfe, args.selected_warm_sigma, args.tolerance)
    _plot_c(output, oracle_rows, nstar_rows, args.tolerance)

    selected = [row for row in oracle_rows if row["requested_nfe"] == args.selected_nfe]
    cold_lookup = {
        (row["episode"], row["control_chunk_index"]): row["overlap_rmse"]
        for row in selected
        if row["kind"] == "cold"
    }
    paired = [
        (cold_lookup[(row["episode"], row["control_chunk_index"])], row["overlap_rmse"])
        for row in selected
        if row["kind"] == "warm"
        and row["start_sigma"] == args.selected_warm_sigma
        and (row["episode"], row["control_chunk_index"]) in cold_lookup
    ]
    benefit_rows = [
        {
            "episode": row["episode"],
            "suite_name": row["suite_name"],
            "task_id": row["task_id"],
            "episode_id": row["episode_id"],
            "control_chunk_index": row["control_chunk_index"],
            "env_step": row["env_step"],
            "nfe": args.selected_nfe,
            "start_sigma": args.selected_warm_sigma,
            "cold_overlap_rmse": cold_lookup[(row["episode"], row["control_chunk_index"])],
            "warm_overlap_rmse": row["overlap_rmse"],
            "benefit": (
                cold_lookup[(row["episode"], row["control_chunk_index"])]
                - row["overlap_rmse"]
            ),
        }
        for row in selected
        if row["kind"] == "warm"
        and row["start_sigma"] == args.selected_warm_sigma
        and (row["episode"], row["control_chunk_index"]) in cold_lookup
    ]
    benefit_rows.sort(key=lambda row: row["benefit"], reverse=True)
    _write_csv(output / "B_warm_start_examples.csv", benefit_rows)

    selected_states = {
        (row["episode"], row["control_chunk_index"]) for row in benefit_rows
    }
    required_rows = []
    for episode, chunk in sorted(selected_states):
        state_rows = [
            row
            for row in oracle_rows
            if (row["episode"], row["control_chunk_index"]) == (episode, chunk)
        ]
        cold_candidates = [
            row["actual_nfe"]
            for row in state_rows
            if row["kind"] == "cold" and row["overlap_rmse"] < args.tolerance
        ]
        warm_candidates = [
            row["actual_nfe"]
            for row in state_rows
            if row["kind"] == "warm"
            and row["start_sigma"] == args.selected_warm_sigma
            and row["overlap_rmse"] < args.tolerance
        ]
        required_rows.append(
            {
                "episode": episode,
                "control_chunk_index": chunk,
                "tolerance": args.tolerance,
                "cold_required_nfe": min(cold_candidates) if cold_candidates else None,
                "warm_required_nfe": min(warm_candidates) if warm_candidates else None,
            }
        )
    _write_csv(output / "B_required_refinement.csv", required_rows)
    cold_required = [
        row["cold_required_nfe"]
        for row in required_rows
        if row["cold_required_nfe"] is not None
    ]
    warm_required = [
        row["warm_required_nfe"]
        for row in required_rows
        if row["warm_required_nfe"] is not None
    ]
    required_summary = {
        "tolerance": args.tolerance,
        "paired_states": len(required_rows),
        "cold_reached_tolerance": len(cold_required),
        "cold_median_required_nfe": (
            float(np.median(cold_required)) if cold_required else None
        ),
        "warm_reached_tolerance": len(warm_required),
        "warm_median_required_nfe": (
            float(np.median(warm_required)) if warm_required else None
        ),
    }

    task_keys = sorted(
        {(episode["suite_name"], episode["task_id"]) for episode in episodes}
    )
    task_rows = []
    for suite, task_id in task_keys:
        a_group = [
            row
            for row in transitions
            if (row["suite_name"], row["task_id"]) == (suite, task_id)
        ]
        b_group = [
            row
            for row in benefit_rows
            if (row["suite_name"], row["task_id"]) == (suite, task_id)
        ]
        c_group = [
            row
            for row in nstar_rows
            if (row["suite_name"], row["task_id"]) == (suite, task_id)
        ]
        task_nstar = [row["required_nfe"] for row in c_group]
        task_rows.append(
            {
                "suite_name": suite,
                "task_id": task_id,
                "a_transitions": len(a_group),
                "a_mean_tail_rmse": _mean(row["tail_rmse"] for row in a_group),
                "a_median_tail_rmse": float(np.median([row["tail_rmse"] for row in a_group])),
                "a_mean_arm_rmse": _mean(row["tail_arm_rmse"] for row in a_group),
                "a_mean_gripper_mae": _mean(row["tail_gripper_mae"] for row in a_group),
                "a_mean_prefix_4_rmse": _mean(
                    row["prefix_4_rmse"]
                    for row in a_group
                    if "prefix_4_rmse" in row
                ),
                "b_paired_states": len(b_group),
                "b_cold_overlap_rmse": _mean(
                    row["cold_overlap_rmse"] for row in b_group
                ),
                "b_warm_overlap_rmse": _mean(
                    row["warm_overlap_rmse"] for row in b_group
                ),
                "b_warm_win_rate": _mean(
                    float(row["benefit"] > 0.0) for row in b_group
                ),
                "c_nstar_states": len(task_nstar),
                "c_nstar_min": min(task_nstar) if task_nstar else None,
                "c_nstar_median": (
                    float(np.median(task_nstar)) if task_nstar else None
                ),
                "c_nstar_max": max(task_nstar) if task_nstar else None,
                "c_nstar_iqr": (
                    float(np.percentile(task_nstar, 75) - np.percentile(task_nstar, 25))
                    if task_nstar
                    else math.nan
                ),
            }
        )
    _write_csv(output / "ABC_task_summary.csv", task_rows)

    cold_mean = _mean(pair[0] for pair in paired)
    warm_mean = _mean(pair[1] for pair in paired)
    win_rate = _mean(float(warm < cold) for cold, warm in paired)
    near4 = _mean(row.get("prefix_4_rmse", math.nan) for row in transitions)
    tail = _mean(row["tail_rmse"] for row in transitions)
    near4_values = [row["prefix_4_rmse"] for row in transitions if "prefix_4_rmse" in row]
    tail_values = [row["tail_rmse"] for row in transitions]
    near4_median = float(np.median(near4_values))
    tail_median = float(np.median(tail_values))
    near4_below_01 = float(np.mean(np.asarray(near4_values) < 0.1))
    prefix_rows = [
        {
            "prefix_length": k,
            "count": len(values),
            "mean_rmse": _mean(values),
            "median_rmse": float(np.median(values)),
        }
        for k in (1, 2, 4, 8, 16, 32)
        if (values := [row[f"prefix_{k}_rmse"] for row in transitions if f"prefix_{k}_rmse" in row])
    ]
    _write_csv(output / "A_prefix_summary.csv", prefix_rows)
    nstar_values = [row["required_nfe"] for row in nstar_rows]
    nstar_iqr = (
        float(np.percentile(nstar_values, 75) - np.percentile(nstar_values, 25))
        if nstar_values
        else math.nan
    )
    signals = {
        "previous_action_reuse_feasible": bool(
            near4_median < tail_median and near4_below_01 >= 0.75
        ),
        "warm_start_reduces_refinement": bool(
            paired and warm_mean < 0.9 * cold_mean and win_rate >= 0.6
        ),
        "required_nfe_strongly_non_uniform": bool(
            nstar_values
            and (nstar_iqr >= 2.0 or max(nstar_values) - min(nstar_values) >= 4)
        ),
    }
    signals["proceed_to_video_dit_prediction"] = all(signals.values())
    baseline_fields = {
        "action_horizon": "action_horizon",
        "actions_executed_before_replan": "configured_replan_steps",
        "action_dimension": "action_dim",
        "full_refinement_nfe": "n_max",
    }
    baseline_facts = {}
    for label, field in baseline_fields.items():
        values = sorted({int(episode[field]) for episode in episodes})
        if len(values) != 1:
            raise ValueError(f"Mixed {field} values across audit episodes: {values}")
        baseline_facts[label] = values[0]
    baseline_facts.update(
        {
            "flow_state": "x_sigma=(1-sigma)*clean + sigma*noise",
            "integration": "explicit Euler from sigma=1 (noise) to sigma=0 (clean)",
            "released_checkpoint_sigma_shift": 5.0,
            "initial_noise": "torch.randn in FastWAM.infer_action on rand_device=cpu",
            "sampling": "stochastic when seed is None or changed; released evaluation passes seed=42 to each call, so identical inputs use identical noise",
            "normalization": "FastWAMProcessor normalized action; _denormalize_action before gripper conversion",
            "chunk_generator": "FastWAM.infer_action",
            "execution_slice": "action_chunk[:replan_steps]",
            "source_commits": sorted(
                {episode.get("official_source_commit", "unknown") for episode in episodes}
            ),
        }
    )
    warm_help_examples = [row for row in benefit_rows if row["benefit"] > 0.0][:5]
    warm_fail_examples = sorted(
        [row for row in benefit_rows if row["benefit"] <= 0.0],
        key=lambda row: row["benefit"],
    )[:5]
    summary = {
        "baseline_facts": baseline_facts,
        "episodes": len(episodes),
        "successful_episodes": sum(bool(episode.get("success")) for episode in episodes),
        "tasks": len({(episode["suite_name"], episode["task_id"]) for episode in episodes}),
        "valid_transitions": len(transitions),
        "recorded_replans": sum(len(ep["replans"]) for ep in episodes),
        "oracle_states": len({(row["episode"], row["control_chunk_index"]) for row in oracle_rows}),
        "oracle_metric_rows": len(oracle_rows),
        "mean_prefix_4_rmse": near4,
        "median_prefix_4_rmse": near4_median,
        "prefix_4_fraction_below_0_1": near4_below_01,
        "mean_tail_rmse": tail,
        "median_tail_rmse": tail_median,
        "mean_tail_arm_rmse": _mean(row["tail_arm_rmse"] for row in transitions),
        "mean_tail_gripper_mae": _mean(row["tail_gripper_mae"] for row in transitions),
        "prefix_summary": prefix_rows,
        "selected_comparison": {
            "nfe": args.selected_nfe,
            "warm_start_sigma": args.selected_warm_sigma,
            "paired_states": len(paired),
            "cold_overlap_rmse_mean": cold_mean,
            "warm_overlap_rmse_mean": warm_mean,
            "overlap_relative_reduction": (
                (cold_mean - warm_mean) / cold_mean if cold_mean else 0.0
            ),
            "warm_win_rate": win_rate,
        },
        "warm_grid_summary": warm_grid_rows,
        "selected_required_refinement": required_summary,
        "nstar": {
            "tolerance": args.tolerance,
            "count": len(nstar_values),
            "min": min(nstar_values) if nstar_values else None,
            "max": max(nstar_values) if nstar_values else None,
            "median": float(np.median(nstar_values)) if nstar_values else None,
            "iqr": nstar_iqr,
        },
        "nstar_tolerance_sensitivity": sensitivity_rows,
        "decision_criteria": {
            "reuse": "median prefix-4 RMSE < median tail RMSE and at least 75% of prefix-4 comparisons are <0.1 normalized RMSE",
            "warm": "fixed warm setting lowers same-NFE mean error by >=10% and wins >=60% of states",
            "dynamic": "N* IQR >=2 or observed range >=4 at the stated tolerance",
        },
        "task_summary": task_rows,
        "warm_start_examples": {
            "helps": warm_help_examples,
            "fails_or_ties": warm_fail_examples,
        },
        "answers": signals,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    def _example_lines(rows: list[dict[str, Any]]) -> str:
        if not rows:
            return "- None observed in the selected comparison."
        return "\n".join(
            (
                f"- {row['episode']} chunk {row['control_chunk_index']} "
                f"(env step {row['env_step']}): cold={row['cold_overlap_rmse']:.6f}, "
                f"warm={row['warm_overlap_rmse']:.6f}, benefit={row['benefit']:.6f}"
            )
            for row in rows
        )

    help_lines = _example_lines(warm_help_examples)
    fail_lines = _example_lines(warm_fail_examples)
    prefix_table = "\n".join(
        f"| {r['prefix_length']} | {r['count']} | {r['mean_rmse']:.6f} | {r['median_rmse']:.6f} |"
        for r in prefix_rows
    )
    grid_table = "\n".join(
        f"| {r['start_sigma']:g} | {r['requested_nfe']} | {r['actual_nfe']} | "
        f"{r['cold_overlap_rmse']:.6f} | {r['warm_overlap_rmse']:.6f} | "
        f"{r['cold_full_rmse']:.6f} | {r['warm_full_rmse']:.6f} | {r['warm_win_rate']:.1%} |"
        for r in warm_grid_rows
    )
    task_table = "\n".join(
        f"| {r['suite_name']}/task{r['task_id']} | {r['a_transitions']} | "
        f"{r['a_mean_prefix_4_rmse']:.4f} | {r['a_mean_tail_rmse']:.4f} | "
        f"{r['a_mean_arm_rmse']:.4f} | {r['a_mean_gripper_mae']:.4f} | "
        f"{r['b_warm_win_rate']:.1%} | {r['c_nstar_min']}/{r['c_nstar_median']:g}/{r['c_nstar_max']} |"
        for r in task_rows
    )
    sensitivity_table = "\n".join(
        f"| {r['tolerance']:g} | {r['states']} | {r['min']} | {r['p25']:g} | "
        f"{r['median']:g} | {r['p75']:g} | {r['max']} |"
        for r in sensitivity_rows
    )
    report = f"""# Fast-WAM adaptive action refinement feasibility audit

Data: {summary['episodes']} episodes ({summary['successful_episodes']} successful), {summary['tasks']} tasks, {summary['valid_transitions']} consecutive replanning transitions.

All {summary['recorded_replans']} baseline replans were recorded. The oracle evaluates
the first eight replans per episode (or fewer if the episode terminates), giving
{summary['oracle_states']} cold-start states and {len(paired)} states with a previous tail.
These are correlated states from a small task sample, not a full benchmark estimate.

## Baseline implementation facts

- Action horizon H: {baseline_facts['action_horizon']}
- Actions executed before replanning E: {baseline_facts['actions_executed_before_replan']}
- Action dimension D: {baseline_facts['action_dimension']}
- Full refinement count Nmax: {baseline_facts['full_refinement_nfe']}
- Flow state: `{baseline_facts['flow_state']}`
- Integration: {baseline_facts['integration']}
- Released-checkpoint sigma shift: {baseline_facts['released_checkpoint_sigma_shift']}
- Initial noise: {baseline_facts['initial_noise']}
- Sampling behavior: {baseline_facts['sampling']}
- Chunk generator: `{baseline_facts['chunk_generator']}`
- Normalization: {baseline_facts['normalization']}
- Execution selection: `{baseline_facts['execution_slice']}`

## Experiment A

- Mean normalized prefix-4 RMSE: {near4:.6f}
- Median normalized prefix-4 RMSE: {near4_median:.6f}
- Prefix-4 comparisons below 0.1 RMSE: {near4_below_01:.1%}
- Mean normalized full-tail RMSE: {tail:.6f}
- Median normalized full-tail RMSE: {tail_median:.6f}
- Mean continuous-arm tail RMSE: {summary['mean_tail_arm_rmse']:.6f}
- Mean gripper tail absolute error: {summary['mean_tail_gripper_mae']:.6f}

| Prefix length | Transitions | Mean RMSE | Median RMSE |
| ---: | ---: | ---: | ---: |
{prefix_table}

The per-offset curve is not evidence of a monotonic increase with future offset.
Reuse is supported by frequent small errors, with occasional large divergences;
the task summary below exposes variation hidden by the aggregate.

[A1: error versus future offset](A1_error_vs_future_offset.png) ·
[A2: successful trajectories](A2_tail_divergence_trajectories.png) ·
[A3: tail-divergence distribution](A3_tail_divergence_distribution.png) ·
[per-offset data](A_offset_summary.csv) · [per-transition data](A_transitions.csv)

## Experiment B

At N={args.selected_nfe}, sigma={args.selected_warm_sigma:g}, over {len(paired)} paired states:

- Cold overlap RMSE: {cold_mean:.6f}
- Warm overlap RMSE: {warm_mean:.6f}
- Relative overlap-error reduction: {(cold_mean - warm_mean) / cold_mean:.1%}
- Warm-start win rate: {win_rate:.1%}

This setting was selected from the exploratory oracle grid; `B_grid_summary.csv` reports every tested setting.

The prior is the previous normalized action tail, left-aligned; the newly exposed
suffix is zero-filled. Initialization is `(1-sigma)*prior + sigma*baseline_noise`.
The schedule uses `u0=sigma/(shift-(shift-1)*sigma)`, evenly spaces u from u0 to 0,
then applies `phi(u)=shift*u/(1+(shift-1)*u)` before Euler integration. Cold schedules
span the full noise-to-clean interval at every NFE. At sigma=0, direct reuse makes
zero Action-DiT calls; at sigma=1, the cold output is reused as an identity control.
Nmax cold outputs are also the stored baseline, not an independent repeat sample.

All equal-NFE entries and both B1 curves use the same paired states. Full-horizon
RMSE includes the zero-filled suffix, while overlap RMSE covers only the old tail.

| sigma | Requested NFE | Warm actual NFE | Cold overlap | Warm overlap | Cold full | Warm full | Warm win rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{grid_table}

At overlap RMSE < {args.tolerance:g}, cold start reached the tolerance in {required_summary['cold_reached_tolerance']}/{required_summary['paired_states']} states (median required NFE {required_summary['cold_median_required_nfe']}), while warm start reached it in {required_summary['warm_reached_tolerance']}/{required_summary['paired_states']} states (median {required_summary['warm_median_required_nfe']}). Failures to reach the threshold are not dropped from the stated coverage.

Strongest observed warm-start improvements:

{help_lines}

Observed failures or ties:

{fail_lines}

[B1: paired convergence](B1_warm_vs_cold_convergence.png) ·
[B2: overlap and full-horizon heatmaps](B2_warm_grid_heatmap.png) ·
[B3: benefit along trajectories](B3_warm_benefit_trajectories.png) ·
[B4: required refinement and coverage](B4_required_refinement.png) ·
[required-refinement states](B_required_refinement.csv)

## Experiment C

At normalized full-horizon RMSE tolerance {args.tolerance:g}, N* has min={summary['nstar']['min']}, median={summary['nstar']['median']}, max={summary['nstar']['max']}, IQR={nstar_iqr:.3f}.

Threshold sensitivity is reported in `C_tolerance_sensitivity.csv`.

| Full-horizon tolerance | States | Min N* | P25 | Median | P75 | Max |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{sensitivity_table}

[C1: easy and hard convergence curves](C1_nfe_convergence_curves.png) ·
[C2: required-NFE distribution](C2_required_nfe_distribution.png) ·
[C3: required NFE along trajectories](C3_required_nfe_trajectories.png) ·
[per-state N*](C_required_nfe.csv) · [raw convergence data](BC_oracle_metrics.csv)

## A4 / C4: task-wise summary

B uses N={args.selected_nfe}, sigma={args.selected_warm_sigma:g}; C uses full-horizon tolerance {args.tolerance:g}.

| Task | A transitions | A prefix-4 mean | A tail mean | A arm RMSE | A gripper MAE | B warm win rate | C min/median/max N* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{task_table}

## Interpretation limits

The grid setting, tolerances, and heuristic decision rules are exploratory and
were not preregistered. Warm and reduced-NFE alternatives were evaluated at baseline
observations; only cold full-NFE actions controlled the simulator. Distance to the
10-step reference does not establish retained closed-loop success or measured wall-clock
speedup. The intervention changes both the prior and the integration interval; a
matched-interval zero/random-prior ablation would be needed to isolate prior content.
The renderer used the documented OSMesa fallback; policy inference remained on CUDA.

The evidence supports a bounded next investigation of representation predictability.
It does not establish that Video-DiT features predict N* or sigma, and no predictor,
training, fine-tuning, or final adaptive method is part of this audit.

## Four decisions

1. Does previous-action reuse appear feasible? **{signals['previous_action_reuse_feasible']}**
2. Does warm start actually reduce refinement? **{signals['warm_start_reduces_refinement']}**
3. Is required NFE strongly non-uniform? **{signals['required_nfe_strongly_non_uniform']}**
4. Is it worth proceeding to Video-DiT feature prediction? **{signals['proceed_to_video_dit_prediction']}**

Task-wise A/B/C statistics are in `ABC_task_summary.csv`. These exploratory decisions use the explicit criteria recorded in `summary.json`; raw tables and plots remain the authoritative outputs.
"""
    (output / "REPORT.md").write_text(report, encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="evaluation output root")
    parser.add_argument("--output", type=Path, required=True, help="analysis output directory")
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--selected-nfe", type=int, default=2)
    parser.add_argument("--selected-warm-sigma", type=float, default=0.75)
    return parser.parse_args()


if __name__ == "__main__":
    result = analyze(parse_args())
    print(json.dumps(result, indent=2))
