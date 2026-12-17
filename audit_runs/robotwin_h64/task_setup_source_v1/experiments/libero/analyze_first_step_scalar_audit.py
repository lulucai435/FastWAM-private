"""Analyze predeclared training-free first-step Action-DiT scalar scores."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata, spearmanr

from extract_current_action_nstar_audit import ACTION_FEATURE_LAYERS
from followup_refinement_audit import write_json


TOLERANCES = (0.005, 0.01, 0.02)
PRIMARY_TOLERANCE = 0.01
RIDGE_REFERENCE_RHO = 0.6764183664604967
BOOTSTRAP_DRAWS = 10000
TOP_COUNT = 5


def score_catalog():
    scores = [
        ("velocity_rms", "velocity"),
        ("velocity_std", "velocity"),
        ("velocity_max_abs", "velocity"),
        ("velocity_mae", "velocity"),
        ("velocity_temporal_diff_rms", "velocity"),
        ("clean_first_diff_rms_all", "clean_action"),
        ("clean_first_diff_rms_arm", "clean_action"),
        ("clean_first_diff_rms_gripper", "clean_action"),
        ("clean_second_diff_rms_all", "clean_action"),
        ("clean_second_diff_rms_arm", "clean_action"),
        ("clean_second_diff_rms_gripper", "clean_action"),
        ("clean_rms", "clean_action"),
    ]
    scores.extend((f"hidden_rms_l{layer}", "hidden") for layer in ACTION_FEATURE_LAYERS)
    scores.extend((f"token_dispersion_l{layer}", "hidden") for layer in ACTION_FEATURE_LAYERS)
    scores.extend((name, "depth_change") for name in (
        "depth_cosine_distance_sum", "depth_relative_l2_sum",
    ))
    return [dict(score=name, family=family, predeclared=True) for name, family in scores]


def rms(values):
    values = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean(values ** 2)))


def cosine_distance(left, right):
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return 0.0 if denominator == 0 else float(1.0 - np.dot(left, right) / denominator)


def relative_l2(left, right):
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    return float(np.linalg.norm(right - left) / max(np.linalg.norm(left), 1e-12))


def compute_scores(arrays):
    velocity = arrays["first_velocity"].astype(np.float64)
    clean = arrays["first_clean_action"].astype(np.float64)
    pooled = arrays["hidden_pooled"].astype(np.float64)
    first_diff = np.diff(clean, axis=0)
    second_diff = np.diff(clean, n=2, axis=0)
    result = dict(
        velocity_rms=rms(velocity),
        velocity_std=float(np.std(velocity)),
        velocity_max_abs=float(np.max(np.abs(velocity))),
        velocity_mae=float(np.mean(np.abs(velocity))),
        velocity_temporal_diff_rms=rms(np.diff(velocity, axis=0)),
        clean_first_diff_rms_all=rms(first_diff),
        clean_first_diff_rms_arm=rms(first_diff[:, :-1]),
        clean_first_diff_rms_gripper=rms(first_diff[:, -1]),
        clean_second_diff_rms_all=rms(second_diff),
        clean_second_diff_rms_arm=rms(second_diff[:, :-1]),
        clean_second_diff_rms_gripper=rms(second_diff[:, -1]),
        clean_rms=rms(clean),
    )
    for index, layer in enumerate(ACTION_FEATURE_LAYERS):
        result[f"hidden_rms_l{layer}"] = float(arrays["hidden_rms"][index])
        result[f"token_dispersion_l{layer}"] = float(arrays["hidden_token_dispersion"][index])
    result["depth_cosine_distance_sum"] = sum(
        cosine_distance(pooled[index], pooled[index + 1])
        for index in range(len(pooled) - 1)
    )
    result["depth_relative_l2_sum"] = sum(
        relative_l2(pooled[index], pooled[index + 1])
        for index in range(len(pooled) - 1)
    )
    if set(result) != {row["score"] for row in score_catalog()}:
        raise AssertionError("Predeclared score catalog and implementation differ.")
    return result


def task_key(row):
    return f"{row['suite_name']}:task{int(row['task_id']):02d}"


def finite_spearman(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    value = spearmanr(x, y).statistic
    return None if not np.isfinite(value) else float(value)


def auc(target, score):
    target = np.asarray(target, dtype=bool)
    score = np.asarray(score, dtype=np.float64)
    positives, negatives = int(target.sum()), int((~target).sum())
    if positives == 0 or negatives == 0:
        return None
    ranks = rankdata(score, method="average")
    return float((ranks[target].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Refusing to write empty table: {path}")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_states(feature_root: Path):
    rows = []
    for metadata_path in sorted((feature_root / "metadata").glob("*.json")):
        metadata = json.loads(metadata_path.read_text())
        with np.load(metadata["feature_file"], allow_pickle=False) as arrays:
            scores = compute_scores(arrays)
        labels = {float(key): int(value) for key, value in metadata["labels"].items()}
        row = dict(
            state_id=metadata["state_id"], suite_name=metadata["suite_name"],
            task_id=int(metadata["task_id"]), episode_id=int(metadata["episode_id"]),
            control_chunk_index=int(metadata["control_chunk_index"]),
            **{f"nstar_{tolerance:g}": labels[tolerance] for tolerance in TOLERANCES},
            **scores,
        )
        rows.append(row)
    if len(rows) != 295 or len({row["state_id"] for row in rows}) != 295:
        raise ValueError(f"Expected 295 unique states, got {len(rows)}")
    if len({task_key(row) for row in rows}) != 12:
        raise ValueError("Expected 12 task groups.")
    return rows


def summarize(rows):
    catalog = score_catalog()
    summaries, all_task_rows = [], []
    for score_info in catalog:
        score = score_info["score"]
        values = [row[score] for row in rows]
        for tolerance in TOLERANCES:
            target_name = f"nstar_{tolerance:g}"
            target = [row[target_name] for row in rows]
            global_rho = finite_spearman(values, target)
            task_correlations = []
            for task in sorted({task_key(row) for row in rows}):
                selected = [row for row in rows if task_key(row) == task]
                rho = finite_spearman(
                    [row[score] for row in selected],
                    [row[target_name] for row in selected],
                )
                all_task_rows.append(dict(
                    score=score, family=score_info["family"], tolerance=tolerance,
                    task=task, states=len(selected), spearman_rho=rho,
                ))
                if rho is not None:
                    task_correlations.append(rho)
            macro = None if not task_correlations else float(np.mean(task_correlations))
            same_sign = 0 if global_rho is None else sum(
                np.sign(rho) == np.sign(global_rho) for rho in task_correlations if rho != 0
            )
            rng = np.random.default_rng(
                20260914 + catalog.index(score_info) * 10 + TOLERANCES.index(tolerance)
            )
            if task_correlations:
                correlations = np.asarray(task_correlations)
                draws = rng.choice(
                    correlations, size=(BOOTSTRAP_DRAWS, len(correlations)), replace=True
                ).mean(axis=1)
                low, high = np.quantile(draws, (0.025, 0.975))
            else:
                low = high = None
            summaries.append(dict(
                score=score, family=score_info["family"], tolerance=tolerance,
                states=len(rows), global_spearman_rho=global_rho,
                task_macro_spearman_rho=macro,
                finite_tasks=len(task_correlations), same_sign_tasks=int(same_sign),
                task_bootstrap_low=None if low is None else float(low),
                task_bootstrap_high=None if high is None else float(high),
            ))
    return summaries, all_task_rows


def difficulty_class(nstar):
    return "easy" if nstar <= 4 else "medium" if nstar <= 7 else "hard"


def diagnostics(rows, primary, top_names):
    bins, suites, auc_rows = [], [], []
    primary_lookup = {row["score"]: row for row in primary}
    for score in top_names:
        for label in ("easy", "medium", "hard"):
            values = np.asarray([
                row[score] for row in rows
                if difficulty_class(row["nstar_0.01"]) == label
            ], dtype=np.float64)
            bins.append(dict(
                score=score, difficulty=label, states=len(values),
                mean=float(values.mean()), std=float(values.std()),
                median=float(np.median(values)), q25=float(np.quantile(values, 0.25)),
                q75=float(np.quantile(values, 0.75)),
            ))
        for suite in sorted({row["suite_name"] for row in rows}):
            selected = [row for row in rows if row["suite_name"] == suite]
            suites.append(dict(
                score=score, suite_name=suite, states=len(selected),
                spearman_rho=finite_spearman(
                    [row[score] for row in selected],
                    [row["nstar_0.01"] for row in selected],
                ),
            ))
    for info in score_catalog():
        score = info["score"]
        rho = primary_lookup[score]["global_spearman_rho"]
        for threshold in (6, 8):
            raw_auc = auc(
                [row["nstar_0.01"] >= threshold for row in rows],
                [row[score] for row in rows],
            )
            auc_rows.append(dict(
                score=score, family=info["family"], hard_threshold=threshold,
                raw_higher_score_auroc=raw_auc,
                global_relationship_direction="positive" if rho >= 0 else "negative",
                direction_aligned_auroc=raw_auc if rho >= 0 else 1.0 - raw_auc,
            ))
    return bins, suites, auc_rows


def plots(output, rows, primary, top_names):
    top_three = top_names[:3]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    rng = np.random.default_rng(20260914)
    for axis, score in zip(axes, top_three):
        target = np.asarray([row["nstar_0.01"] for row in rows])
        values = np.asarray([row[score] for row in rows])
        axis.scatter(target + rng.uniform(-0.12, 0.12, len(target)), values, s=12, alpha=0.35)
        unique = sorted(set(target))
        axis.plot(unique, [values[target == n].mean() for n in unique], marker="o", color="black")
        axis.set(title=score, xlabel="N* at delta=.01", ylabel="score")
        axis.grid(alpha=0.2)
    fig.suptitle("Strongest predeclared first-step scalar scores")
    fig.tight_layout()
    fig.savefig(output / "top_scores_vs_nstar.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(top_names), figsize=(4 * len(top_names), 4))
    for axis, score in zip(np.atleast_1d(axes), top_names):
        groups = [[row[score] for row in rows if difficulty_class(row["nstar_0.01"]) == label]
                  for label in ("easy", "medium", "hard")]
        axis.boxplot(groups, tick_labels=("easy", "medium", "hard"), showfliers=False)
        axis.set(title=score, ylabel="score")
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle("Score distributions by refinement difficulty")
    fig.tight_layout()
    fig.savefig(output / "top_score_difficulty_bins.png", dpi=180)
    plt.close(fig)

    by_score_tolerance = {(row["score"], float(row["tolerance"])): row for row in primary}
    fig, axis = plt.subplots(figsize=(8, 5))
    for score in top_names:
        axis.plot(
            TOLERANCES,
            [by_score_tolerance[(score, tolerance)]["global_spearman_rho"] for tolerance in TOLERANCES],
            marker="o", label=score,
        )
    axis.axhline(RIDGE_REFERENCE_RHO, color="black", ls="--", lw=1, label="hidden ridge reference")
    axis.set(xlabel="N* tolerance", ylabel="signed global Spearman rho",
             title="Tolerance sensitivity of strongest natural scalars")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "tolerance_sensitivity.png", dpi=180)
    plt.close(fig)


def render_report(output, ranking, summaries, top_task_rows, suites, bins, auc_rows):
    best = ranking[0]
    abs_rho = abs(best["global_spearman_rho"])
    sign_fraction = best["same_sign_tasks"] / max(best["finite_tasks"], 1)
    stable = sign_fraction >= 0.75 and abs(best["task_macro_spearman_rho"] or 0.0) >= 0.3
    category = "strong" if abs_rho >= 0.5 and stable else "moderate" if abs_rho >= 0.3 else "weak"
    rule_justified = category == "strong"
    lines = [
        "# Fast-WAM first-step training-free difficulty score audit", "",
        "## Answer", "",
        f"The strongest predeclared natural scalar is `{best['score']}` with global Spearman rho={best['global_spearman_rho']:.3f}, task-macro rho={best['task_macro_spearman_rho']:.3f}, and same-sign direction in {best['same_sign_tasks']}/{best['finite_tasks']} finite task correlations. Under the predeclared interpretation guide this is **{category}**.",
        ("This is strong and stable enough to justify a separate training-free N-rule study; no rule is fit here."
         if rule_justified else
         "This is not strong and stable enough to justify fitting a training-free N rule. The evidence favors returning to the existing first-step hidden-feature selector."),
        f"The existing learned hidden-feature ridge reference remains rho={RIDGE_REFERENCE_RHO:.3f}; it is a reference ceiling, not refit in this audit.", "",
        "## Ranked predeclared scores — primary delta=.01", "",
        "| rank | score | family | global rho | task-macro rho | same-sign tasks | task bootstrap 95% CI | AUROC N*>=8 aligned |", "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    auc_lookup = {(row["score"], row["hard_threshold"]): row for row in auc_rows}
    for rank, row in enumerate(ranking, 1):
        auc8 = auc_lookup[(row["score"], 8)]["direction_aligned_auroc"]
        macro = "NA" if row["task_macro_spearman_rho"] is None else f"{row['task_macro_spearman_rho']:.3f}"
        lines.append(
            f"| {rank} | {row['score']} | {row['family']} | {row['global_spearman_rho']:.3f} | {macro} | "
            f"{row['same_sign_tasks']}/{row['finite_tasks']} | [{row['task_bootstrap_low']:.3f}, {row['task_bootstrap_high']:.3f}] | {auc8:.3f} |"
        )
    lines += [
        "", "## Protocol and invariants", "",
        "All 24 candidates above were declared before inspecting their N* relationships. They are direct scalar reductions of the already-required first sigma=1 Action-DiT forward. No predictor, projection, threshold, score combination, selector, or adaptive sampler is trained or implemented.",
        "The first clean action is reconstructed through the released scheduler operation `scheduler.step(v, delta=-sigma, x_sigma)`. This follows the implementation's `x_next = x + v*delta` update and `training_target = noise - clean`; at sigma=1 it is `noise - velocity`.",
        "Hidden token RMS and token dispersion are reduced in flight and full hidden tensors are never stored. Capturing statistics adds zero Action-DiT calls; the ordinary NFE10 replay still has exactly 10 backbone calls.", "",
        "## Cross-task and suite stability", "",
        "Per-task correlations for the top five scores are in `top_per_task_correlations.csv`; suite-pooled correlations are in `top_suite_correlations.csv`. These are required for interpreting pooled rho and expose sign reversals or suite dependence.", "",
        "## Sensitivity and diagnostics", "",
        "Complete delta=.005/.01/.02 results are in `scalar_sensitivity.csv`. Easy/medium/hard descriptive distributions are in `difficulty_bin_distributions.csv`; raw and relationship-aligned AUROC for N*>=6 and N*>=8 are in `auroc.csv`.", "",
        "![Scores versus N*](top_scores_vs_nstar.png)", "",
        "![Difficulty bins](top_score_difficulty_bins.png)", "",
        "![Tolerance sensitivity](tolerance_sensitivity.png)", "",
        "## Limitations", "",
        "This is a one-checkpoint, one-noise-realization, 12-task diagnostic. Selecting the displayed top five is descriptive and does not make them confirmatory discoveries. AUROC direction alignment uses the global signed relationship only for interpretation; no deployment direction or threshold is fitted.",
    ]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    return dict(
        strongest_score=best["score"], strongest_global_spearman=best["global_spearman_rho"],
        strongest_task_macro_spearman=best["task_macro_spearman_rho"],
        strongest_same_sign_tasks=best["same_sign_tasks"],
        strongest_finite_tasks=best["finite_tasks"], interpretation=category,
        cai_style_natural_scalar_found=rule_justified,
        training_free_n_rule_study_justified=rule_justified,
        return_to_hidden_feature_selector=not rule_justified,
    )


def analyze(feature_root: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    rows = load_states(feature_root)
    summaries, task_rows = summarize(rows)
    primary = [row for row in summaries if float(row["tolerance"]) == PRIMARY_TOLERANCE]
    ranking = sorted(primary, key=lambda row: abs(row["global_spearman_rho"]), reverse=True)
    top_names = [row["score"] for row in ranking[:TOP_COUNT]]
    top_task_rows = [
        row for row in task_rows
        if row["score"] in top_names and float(row["tolerance"]) == PRIMARY_TOLERANCE
    ]
    bins, suites, auc_rows = diagnostics(rows, primary, top_names)
    write_csv(output / "per_state_scores.csv", rows)
    write_csv(output / "primary_ranking.csv", [dict(rank=i + 1, **row) for i, row in enumerate(ranking)])
    write_csv(output / "scalar_sensitivity.csv", summaries)
    write_csv(output / "top_per_task_correlations.csv", top_task_rows)
    write_csv(output / "top_suite_correlations.csv", suites)
    write_csv(output / "difficulty_bin_distributions.csv", bins)
    write_csv(output / "auroc.csv", auc_rows)
    plots(output, rows, summaries, top_names)
    conclusions = render_report(output, ranking, summaries, top_task_rows, suites, bins, auc_rows)
    machine = dict(
        states=295, tasks=12, tolerances=TOLERANCES, primary_tolerance=PRIMARY_TOLERANCE,
        predeclared_scores=len(score_catalog()), score_catalog=score_catalog(),
        ranking=ranking, top_scores=top_names, ridge_reference_rho=RIDGE_REFERENCE_RHO,
        conclusions=conclusions, no_predictor_fit=True, no_threshold_tuning=True,
        no_score_combination=True, no_oracle_rerun=True, no_adaptive_sampler=True,
        extra_action_dit_forwards=0,
    )
    write_json(output / "summary.json", machine)
    print(json.dumps(machine, indent=2))
    return machine


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.features, args.output)
