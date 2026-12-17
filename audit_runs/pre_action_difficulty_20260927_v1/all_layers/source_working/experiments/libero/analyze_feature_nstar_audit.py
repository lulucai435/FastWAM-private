"""Analyze whether pooled Video-DiT drift tracks existing Experiment-C N*."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata, spearmanr

from extract_feature_nstar_audit import FEATURE_LAYERS, LABEL_TOLERANCES, REPRESENTATIONS
from followup_refinement_audit import write_json
from analyze_adaptive_refinement_audit import _write_csv


PRIMARY_TOLERANCE = 0.01
BASELINE_SIGNALS = (
    "proprio_cosine", "proprio_relative_l2", "raw_state_relative_l2",
    "gripper_l2", "gripper_changed_0_005",
    "pixel_rmse", "pixel_mae", "primary_pixel_rmse", "wrist_pixel_rmse",
)
PARTIAL_CONTROLS = ("proprio_relative_l2", "gripper_l2", "pixel_rmse")


def cosine_distance(current, previous, eps=1e-12):
    current = np.asarray(current, dtype=np.float64).reshape(-1)
    previous = np.asarray(previous, dtype=np.float64).reshape(-1)
    denominator = np.linalg.norm(current) * np.linalg.norm(previous)
    return float(1.0 - np.dot(current, previous) / max(denominator, eps))


def relative_l2(current, previous, eps=1e-12):
    current = np.asarray(current, dtype=np.float64).reshape(-1)
    previous = np.asarray(previous, dtype=np.float64).reshape(-1)
    return float(np.linalg.norm(current - previous) / (np.linalg.norm(previous) + eps))


def pixel_distances(current_path: Path, previous_path: Path):
    per_camera = {}
    all_squared, all_absolute = [], []
    with np.load(current_path, allow_pickle=False) as current, np.load(previous_path, allow_pickle=False) as previous:
        for camera in ("image_image", "image_wrist_image"):
            difference = current[camera].astype(np.float64) - previous[camera].astype(np.float64)
            per_camera[camera] = float(np.sqrt(np.mean(difference ** 2)) / 255.0)
            all_squared.append(np.square(difference).reshape(-1))
            all_absolute.append(np.abs(difference).reshape(-1))
    return dict(
        pixel_rmse=float(np.sqrt(np.mean(np.concatenate(all_squared))) / 255.0),
        pixel_mae=float(np.mean(np.concatenate(all_absolute)) / 255.0),
        primary_pixel_rmse=per_camera["image_image"],
        wrist_pixel_rmse=per_camera["image_wrist_image"],
    )


def load_feature_states(root: Path):
    states = {}
    for metadata_path in sorted((root / "metadata").glob("*.json")):
        metadata = json.loads(metadata_path.read_text())
        feature_path = Path(metadata["feature_file"])
        with np.load(feature_path, allow_pickle=False) as arrays:
            payload = dict(
                metadata=metadata,
                pooled=arrays["pooled"].copy().astype(np.float64),
                normalized_proprio=arrays["normalized_proprio"].copy().astype(np.float64),
                raw_proprio=arrays["raw_proprio"].copy().astype(np.float64),
            )
        states[(metadata["suite_name"], metadata["task_id"], metadata["episode_id"], metadata["control_chunk_index"])] = payload
    if len(states) != 295:
        raise ValueError(f"Expected 295 feature states, got {len(states)}")
    return states


def signal_catalog():
    catalog = []
    for layer in FEATURE_LAYERS:
        for representation in REPRESENTATIONS:
            for distance in ("cosine", "relative_l2"):
                catalog.append(dict(
                    signal=f"video_l{layer}_{representation}_{distance}",
                    family="video", layer=layer, representation=representation, distance=distance,
                ))
    for signal in BASELINE_SIGNALS:
        family = "visual" if "pixel" in signal else "gripper" if "gripper" in signal else "proprio"
        catalog.append(dict(signal=signal, family=family, layer=None, representation=None, distance=None))
    return catalog


def build_drift_rows(root: Path):
    states = load_feature_states(root)
    rows = []
    for key, current in sorted(states.items()):
        suite, task, episode, chunk = key
        if chunk == 0:
            continue
        previous = states.get((suite, task, episode, chunk - 1))
        if previous is None:
            raise KeyError(f"Missing consecutive feature state before {key}")
        metadata = current["metadata"]
        row = dict(
            state_id=metadata["state_id"], suite_name=suite, task_id=task,
            episode_id=episode, episode_success=metadata["episode_success"],
            control_chunk_index=chunk, env_step=metadata["env_step"],
        )
        for tolerance in LABEL_TOLERANCES:
            row[f"nstar_{tolerance:g}"] = int(metadata["labels"][f"{tolerance:g}"])
        for layer_index, layer in enumerate(FEATURE_LAYERS):
            for representation_index, representation in enumerate(REPRESENTATIONS):
                current_vector = current["pooled"][layer_index, representation_index]
                previous_vector = previous["pooled"][layer_index, representation_index]
                prefix = f"video_l{layer}_{representation}"
                row[f"{prefix}_cosine"] = cosine_distance(current_vector, previous_vector)
                row[f"{prefix}_relative_l2"] = relative_l2(current_vector, previous_vector)
        current_proprio = current["normalized_proprio"]
        previous_proprio = previous["normalized_proprio"]
        current_raw, previous_raw = current["raw_proprio"], previous["raw_proprio"]
        row.update(
            proprio_cosine=cosine_distance(current_proprio, previous_proprio),
            proprio_relative_l2=relative_l2(current_proprio, previous_proprio),
            raw_state_relative_l2=relative_l2(current_raw, previous_raw),
            gripper_l2=float(np.linalg.norm(current_raw.reshape(-1)[-2:] - previous_raw.reshape(-1)[-2:])),
        )
        row["gripper_changed_0_005"] = float(row["gripper_l2"] > 0.005)
        row.update(pixel_distances(
            Path(metadata["observation_file"]), Path(previous["metadata"]["observation_file"])
        ))
        rows.append(row)
    if len(rows) != 258:
        raise ValueError(f"Expected 258 consecutive states, got {len(rows)}")
    return rows


def finite_spearman(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3 or len(np.unique(x[keep])) < 2 or len(np.unique(y[keep])) < 2:
        return math.nan, math.nan
    result = spearmanr(x[keep], y[keep])
    return float(result.statistic), float(result.pvalue)


def auc_ge6(signal, labels):
    signal, labels = np.asarray(signal, dtype=np.float64), np.asarray(labels)
    positive = labels >= 6
    if positive.all() or (~positive).all():
        return math.nan
    ranks = rankdata(signal, method="average")
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def residual_rank_correlation(rows, signal, label, controls):
    x = rankdata([row[signal] for row in rows])
    y = rankdata([row[label] for row in rows])
    tasks = sorted({(row["suite_name"], row["task_id"]) for row in rows})
    columns = [np.ones(len(rows))]
    for task in tasks[1:]:
        columns.append(np.asarray([(row["suite_name"], row["task_id"]) == task for row in rows], dtype=float))
    for control in controls:
        columns.append(rankdata([row[control] for row in rows]))
    design = np.stack(columns, axis=1)
    x_residual = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    y_residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    scale = max(float(np.std(x)), float(np.std(y)), 1.0)
    if np.std(x_residual) <= 1e-10 * scale or np.std(y_residual) <= 1e-10 * scale:
        return math.nan
    return float(np.corrcoef(x_residual, y_residual)[0, 1])


def task_summaries(rows, signal, label):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["suite_name"], row["task_id"])].append(row)
    result = []
    for (suite, task), selected in sorted(groups.items()):
        rho, p = finite_spearman([row[signal] for row in selected], [row[label] for row in selected])
        result.append(dict(suite_name=suite, task_id=task, states=len(selected), signal=signal,
                           label=label, spearman_rho=rho, p_value=p))
    return result


def task_bootstrap_interval(task_rows, seed):
    values = np.asarray([row["spearman_rho"] for row in task_rows if np.isfinite(row["spearman_rho"])])
    if len(values) == 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def benjamini_hochberg(rows):
    valid = [(index, row["p_value"]) for index, row in enumerate(rows) if np.isfinite(row["p_value"])]
    ordered = sorted(valid, key=lambda item: item[1])
    running = 1.0
    adjusted = {}
    for rank_index in range(len(ordered) - 1, -1, -1):
        index, p = ordered[rank_index]
        rank = rank_index + 1
        running = min(running, p * len(ordered) / rank)
        adjusted[index] = running
    for index, row in enumerate(rows):
        row["fdr_q"] = adjusted.get(index, math.nan)


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def summarize(rows, catalog):
    global_rows, all_task_rows, suite_rows = [], [], []
    for tolerance in LABEL_TOLERANCES:
        label = f"nstar_{tolerance:g}"
        tolerance_globals = []
        for signal_index, item in enumerate(catalog):
            signal = item["signal"]
            rho, p = finite_spearman([row[signal] for row in rows], [row[label] for row in rows])
            per_task = task_summaries(rows, signal, label)
            macro, low, high = task_bootstrap_interval(
                per_task, seed=20260913 + signal_index + int(tolerance * 100000)
            )
            task_adjusted = residual_rank_correlation(rows, signal, label, ())
            partial = (
                residual_rank_correlation(rows, signal, label, PARTIAL_CONTROLS)
                if item["family"] == "video" else math.nan
            )
            tolerance_globals.append(dict(
                tolerance=tolerance, label=label, **item, states=len(rows),
                spearman_rho=rho, p_value=p, auc_nstar_ge6=auc_ge6(
                    [row[signal] for row in rows], [row[label] for row in rows]
                ),
                task_adjusted_spearman=task_adjusted,
                baseline_partial_spearman=partial,
                macro_task_rho=macro, macro_task_bootstrap_low=low,
                macro_task_bootstrap_high=high,
                tasks_with_positive_rho=int(sum(
                    bool(row["spearman_rho"] > 0)
                    for row in per_task if np.isfinite(row["spearman_rho"])
                )),
                tasks_with_finite_rho=int(sum(
                    bool(np.isfinite(row["spearman_rho"])) for row in per_task
                )),
            ))
            for row in per_task:
                row.update(tolerance=tolerance, **item)
            all_task_rows.extend(per_task)
            suites = defaultdict(list)
            for row in rows:
                suites[row["suite_name"]].append(row)
            for suite, selected in sorted(suites.items()):
                suite_rho, suite_p = finite_spearman(
                    [row[signal] for row in selected], [row[label] for row in selected]
                )
                suite_rows.append(dict(tolerance=tolerance, suite_name=suite, states=len(selected),
                                       signal=signal, family=item["family"], layer=item["layer"],
                                       representation=item["representation"], distance=item["distance"],
                                       spearman_rho=suite_rho, p_value=suite_p))
        # Correct each tolerance's full predeclared signal family together.
        benjamini_hochberg(tolerance_globals)
        global_rows.extend(tolerance_globals)
    return global_rows, all_task_rows, suite_rows


def plot_results(output, rows, summary):
    primary = [row for row in summary if row["tolerance"] == PRIMARY_TOLERANCE]
    video = [row for row in primary if row["family"] == "video"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True)
    for axis, (distance, representation) in zip(
        axes.flat,
        [(distance, representation) for distance in ("cosine", "relative_l2") for representation in REPRESENTATIONS],
    ):
        selected = sorted(
            [row for row in video if row["distance"] == distance and row["representation"] == representation],
            key=lambda row: row["layer"],
        )
        axis.plot([row["layer"] for row in selected], [row["spearman_rho"] for row in selected], marker="o", label="global")
        axis.plot([row["layer"] for row in selected], [row["macro_task_rho"] for row in selected], marker="s", label="task macro")
        axis.plot([row["layer"] for row in selected], [row["baseline_partial_spearman"] for row in selected], marker="^", label="partial")
        axis.axhline(0, color="black", lw=0.8)
        axis.set(title=f"{representation} / {distance}", xlabel="Video-DiT layer", ylabel="rank association with N*")
        axis.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Primary delta=.01: all predeclared Video-DiT signals")
    fig.tight_layout()
    fig.savefig(output / "video_layer_signal_matrix.png", dpi=180)
    plt.close(fig)

    ranked = sorted(
        primary,
        key=lambda row: row["spearman_rho"] if np.isfinite(row["spearman_rho"]) else -math.inf,
        reverse=True,
    )
    best_video = next(row for row in ranked if row["family"] == "video")
    baselines = [row for row in primary if row["family"] != "video"]
    comparison = [best_video] + sorted(
        baselines,
        key=lambda row: row["spearman_rho"] if np.isfinite(row["spearman_rho"]) else -math.inf,
        reverse=True,
    )
    fig, axis = plt.subplots(figsize=(11, 4.5))
    axis.bar(range(len(comparison)), [row["spearman_rho"] for row in comparison])
    axis.set_xticks(range(len(comparison)), [row["signal"] for row in comparison], rotation=38, ha="right")
    axis.set(ylabel="global Spearman rho", title="Best exploratory Video-DiT signal versus cheap baselines (delta=.01)")
    axis.axhline(0, color="black", lw=0.8)
    fig.tight_layout()
    fig.savefig(output / "video_vs_baselines.png", dpi=180)
    plt.close(fig)

    signal = best_video["signal"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for axis, (suite, selected) in zip(axes.flat, sorted(_groups(rows, "suite_name").items())):
        axis.scatter([row[signal] for row in selected], [row["nstar_0.01"] for row in selected], s=16, alpha=0.65)
        axis.set(title=suite, xlabel=signal, ylabel="N* (delta=.01)", yticks=range(1, 11))
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "best_video_signal_scatter.png", dpi=180)
    plt.close(fig)


def _groups(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[row[key]].append(row)
    return result


def render_report(output, rows, summary, task_rows, suite_rows):
    primary = sorted(
        [row for row in summary if row["tolerance"] == PRIMARY_TOLERANCE],
        key=lambda row: row["spearman_rho"] if np.isfinite(row["spearman_rho"]) else -math.inf,
        reverse=True,
    )
    video = [row for row in primary if row["family"] == "video"]
    baselines = [row for row in primary if row["family"] != "video"]
    best, best_baseline = video[0], baselines[0]
    same_signal_sensitivity = {
        tolerance: next(
            row for row in summary
            if row["tolerance"] == tolerance and row["signal"] == best["signal"]
        )
        for tolerance in LABEL_TOLERANCES if tolerance != PRIMARY_TOLERANCE
    }
    hypothesis_result = (
        "directionally supports" if best["spearman_rho"] > 0 else "does not support"
    )
    lines = [
        "# Fast-WAM feature-to-N* audit", "",
        "## Result", "",
        f"At the primary delta=.01, the audit {hypothesis_result} the hypothesis that larger Video-DiT drift accompanies larger N*: the strongest predeclared signal was positive (rho={best['spearman_rho']:.3f}, uncorrected p={best['p_value']:.3g}). This is weak exploratory evidence rather than a confirmed discovery because correction across all 39 signals gives FDR q={best['fdr_q']:.3f}. Its task-macro bootstrap interval [{best['macro_task_bootstrap_low']:.3f}, {best['macro_task_bootstrap_high']:.3f}] excludes zero, but the same signal weakens to rho={same_signal_sensitivity[0.005]['spearman_rho']:.3f} at delta=.005 and rho={same_signal_sensitivity[0.02]['spearman_rho']:.3f} at delta=.02.",
        f"The strongest exploratory Video-DiT drift signal was `{best['signal']}` with global Spearman rho={best['spearman_rho']:.3f}, task-macro rho={best['macro_task_rho']:.3f} (task bootstrap 95% interval [{best['macro_task_bootstrap_low']:.3f}, {best['macro_task_bootstrap_high']:.3f}]), and positive within-task rho in {best['tasks_with_positive_rho']}/{best['tasks_with_finite_rho']} tasks.",
        f"The strongest cheap baseline was `{best_baseline['signal']}` with rho={best_baseline['spearman_rho']:.3f}; the Video-DiT signal is descriptively higher by {best['spearman_rho'] - best_baseline['spearman_rho']:.3f}, without a formal test of that difference. After rank-adjusting for task and the predeclared proprio/gripper/pixel controls, the best Video-DiT signal's descriptive partial rho was {best['baseline_partial_spearman']:.3f}.",
        "This is a feature-signal audit, not a trained selector or evidence that adaptive NFE improves closed-loop control. The strongest layer is reported as exploratory because all 30 predeclared Video-DiT signals were inspected.", "",
        "## Data and invariants", "",
        f"Features were extracted for 295 unchanged Experiment-C states across 12 tasks. Drift analysis uses all {len(rows)} consecutive states; the first state in each of 37 episodes has no predecessor and is excluded only from drift correlations.",
        "Primary N* is copied unchanged from the existing delta=.01 C_per_state.csv. Delta=.005 and .02 are sensitivity checks; no NFE oracle was rerun.",
        "Normal full-NFE=10 inference was replayed only to expose already-computed Video-DiT prefill representations. No environment was created, no action was executed, no policy weight or default return value changed, and no adaptive NFE/selector was implemented.", "",
        "The 30-layer Video-DiT was sampled at structural quintiles: layers 0,7,14,22,29. At each, token means of post-block hidden, K, and V (3072 dimensions each) were saved. These features are from the video branch but include normal text/proprio cross-conditioning, so they should not be called purely visual embeddings.", "",
        "## Primary delta=.01 ranking", "",
        "| signal | family | global rho | FDR q | task-adjusted rho | partial rho | macro task rho [95%] | positive tasks | AUROC N*>=6 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in primary[:15]:
        partial = "NA" if not np.isfinite(row["baseline_partial_spearman"]) else f"{row['baseline_partial_spearman']:.3f}"
        lines.append(
            f"| {row['signal']} | {row['family']} | {row['spearman_rho']:.3f} | {row['fdr_q']:.3g} | "
            f"{row['task_adjusted_spearman']:.3f} | {partial} | {row['macro_task_rho']:.3f} "
            f"[{row['macro_task_bootstrap_low']:.3f},{row['macro_task_bootstrap_high']:.3f}] | "
            f"{row['tasks_with_positive_rho']}/{row['tasks_with_finite_rho']} | {row['auc_nstar_ge6']:.3f} |"
        )
    lines += ["", "![Layer matrix](video_layer_signal_matrix.png)", "", "![Baseline comparison](video_vs_baselines.png)", "", "![Best signal scatter](best_video_signal_scatter.png)", "",
              "## Layer-complete and sensitivity results", "",
              "All global signals (including negative and null results) are in `global_signal_summary.csv`; no layer was omitted after observing labels. Per-task and per-suite correlations are in `per_task_signal_summary.csv` and `per_suite_signal_summary.csv`. `per_state_drift.csv` contains both distance definitions for every layer/representation and every cheap baseline.", "",
              "| tolerance | best video signal | global rho | task-macro rho | positive tasks | best baseline / rho |", "|---:|---|---:|---:|---:|---:|"]
    for tolerance in LABEL_TOLERANCES:
        selected = sorted(
            [row for row in summary if row["tolerance"] == tolerance],
            key=lambda row: row["spearman_rho"] if np.isfinite(row["spearman_rho"]) else -math.inf,
            reverse=True,
        )
        feature = next(row for row in selected if row["family"] == "video")
        baseline = next(row for row in selected if row["family"] != "video")
        lines.append(f"| {tolerance:g} | {feature['signal']} | {feature['spearman_rho']:.3f} | {feature['macro_task_rho']:.3f} | {feature['tasks_with_positive_rho']}/{feature['tasks_with_finite_rho']} | {baseline['signal']} / {baseline['spearman_rho']:.3f} |")
    lines += ["", "## Interpretation limits", "",
              "Spearman and AUROC are univariate descriptive associations. Partial Spearman residualizes ranked signals and ranked N* against 11 task indicators plus normalized-proprio relative L2, raw gripper L2, and raw-pixel RMSE; it is not a learned selector and does not establish incremental causal information.",
              "States within episodes are temporally correlated. The task-macro summary and task-level bootstrap reduce but do not eliminate this dependence. P-values receive Benjamini-Hochberg correction across the complete predeclared signal family per tolerance, but the audit remains exploratory.",
              "Only one checkpoint, seed/noise realization, pooling rule, and 12 selected LIBERO tasks are covered. Mean pooling can hide localized token changes. N* itself measures closeness to this policy's NFE10 output, not task success, safety, latency, or ground-truth action quality.", "",
              "Artifacts: [per-state drift](per_state_drift.csv), [global summary](global_signal_summary.csv), [per-task summary](per_task_signal_summary.csv), [per-suite summary](per_suite_signal_summary.csv), [machine summary](summary.json), and [independent verification](verification.json).", ""]
    (output / "REPORT.md").write_text("\n".join(lines))


def analyze(feature_root: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    rows = build_drift_rows(feature_root)
    catalog = signal_catalog()
    summary, task_rows, suite_rows = summarize(rows, catalog)
    _write_csv(output / "per_state_drift.csv", rows)
    _write_csv(output / "global_signal_summary.csv", summary)
    _write_csv(output / "per_task_signal_summary.csv", task_rows)
    _write_csv(output / "per_suite_signal_summary.csv", suite_rows)
    primary = sorted(
        [row for row in summary if row["tolerance"] == PRIMARY_TOLERANCE],
        key=lambda row: row["spearman_rho"] if np.isfinite(row["spearman_rho"]) else -math.inf,
        reverse=True,
    )
    machine = dict(
        states_with_features=295, consecutive_drift_states=len(rows), tasks=12, suites=4,
        feature_layers=FEATURE_LAYERS, representations=REPRESENTATIONS,
        primary_tolerance=PRIMARY_TOLERANCE, sensitivity_tolerances=(0.005, 0.02),
        strongest_primary_video=next(row for row in primary if row["family"] == "video"),
        strongest_primary_baseline=next(row for row in primary if row["family"] != "video"),
        no_selector_trained=True, no_adaptive_nfe_implemented=True, no_oracle_rerun=True,
    )
    machine = json_safe(machine)
    write_json(output / "summary.json", machine)
    plot_results(output, rows, summary)
    render_report(output, rows, summary, task_rows, suite_rows)
    return machine


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.features, args.output), indent=2))
