"""Held-out-task linear-probe audit for current Video/first Action features."""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from analyze_adaptive_refinement_audit import _write_csv
from extract_current_action_nstar_audit import ACTION_FEATURE_LAYERS
from followup_refinement_audit import write_json


PRIMARY_TOLERANCE = 0.01
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
INNER_TASK_FOLDS = 3
BOOTSTRAP_DRAWS = 10000
VIDEO_SELECTION = (
    (14, "v_mean"),
    (22, "v_mean"),
    (29, "post_hidden_mean"),
)


def task_key(row):
    return f"{row['suite_name']}:task{int(row['task_id']):02d}"


def coarse_class(values):
    values = np.asarray(values)
    return np.where(values <= 4, 0, np.where(values <= 7, 1, 2)).astype(int)


def rounded_n(values):
    return np.clip(np.floor(np.asarray(values, dtype=np.float64) + 0.5), 1, 10).astype(int)


def _standardize(train, test):
    train = np.asarray(train, dtype=np.float64)
    test = np.asarray(test, dtype=np.float64)
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale = np.where(scale > 1e-10, scale, 1.0)
    return (train - mean) / scale, (test - mean) / scale


def ridge_predict(train_x, train_y, test_x, alpha):
    """Linear ridge with an intercept, solved in the sample-space dual."""
    train_x, test_x = _standardize(train_x, test_x)
    dimension = max(int(train_x.shape[1]), 1)
    train_x = train_x / math.sqrt(dimension)
    test_x = test_x / math.sqrt(dimension)
    train_y = np.asarray(train_y, dtype=np.float64)
    center = float(train_y.mean())
    kernel = train_x @ train_x.T
    dual = np.linalg.solve(
        kernel + float(alpha) * np.eye(kernel.shape[0], dtype=np.float64),
        train_y - center,
    )
    return center + (test_x @ train_x.T) @ dual


def inner_task_splits(groups):
    unique = sorted(set(groups))
    buckets = [set(unique[index::INNER_TASK_FOLDS]) for index in range(INNER_TASK_FOLDS)]
    groups = np.asarray(groups)
    for held_out in buckets:
        valid = np.asarray([group in held_out for group in groups])
        yield np.flatnonzero(~valid), np.flatnonzero(valid)


def choose_alpha(train_x, train_y, train_groups):
    errors = {alpha: [] for alpha in RIDGE_ALPHAS}
    for inner_train, inner_valid in inner_task_splits(train_groups):
        fold_train, fold_valid = _standardize(
            train_x[inner_train], train_x[inner_valid]
        )
        dimension = max(int(fold_train.shape[1]), 1)
        fold_train = fold_train / math.sqrt(dimension)
        fold_valid = fold_valid / math.sqrt(dimension)
        fold_target = np.asarray(train_y[inner_train], dtype=np.float64)
        center = float(fold_target.mean())
        kernel = fold_train @ fold_train.T
        eigenvalues, eigenvectors = np.linalg.eigh(kernel)
        projected_target = eigenvectors.T @ (fold_target - center)
        cross_kernel = fold_valid @ fold_train.T @ eigenvectors
        for alpha in RIDGE_ALPHAS:
            prediction = center + cross_kernel @ (
                projected_target / (eigenvalues + float(alpha))
            )
            errors[alpha].extend(np.abs(prediction - train_y[inner_valid]).tolist())
    means = {alpha: float(np.mean(values)) for alpha, values in errors.items()}
    # Prefer stronger regularization on an exact tie.
    return min(RIDGE_ALPHAS, key=lambda alpha: (means[alpha], -alpha)), means


def macro_f1(target, prediction):
    scores = []
    for label in (0, 1, 2):
        true_positive = int(np.sum((target == label) & (prediction == label)))
        false_positive = int(np.sum((target != label) & (prediction == label)))
        false_negative = int(np.sum((target == label) & (prediction != label)))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(scores))


def prediction_metrics(target, prediction_continuous):
    target = np.asarray(target, dtype=int)
    prediction_continuous = np.asarray(prediction_continuous, dtype=np.float64)
    prediction = rounded_n(prediction_continuous)
    target_coarse, prediction_coarse = coarse_class(target), coarse_class(prediction)
    rho = (
        np.nan
        if np.ptp(prediction_continuous) == 0 or np.ptp(target) == 0
        else spearmanr(prediction_continuous, target).statistic
    )
    return dict(
        states=int(len(target)),
        exact_accuracy=float(np.mean(prediction == target)),
        mean_absolute_n_error=float(np.mean(np.abs(prediction - target))),
        continuous_mean_absolute_error=float(np.mean(np.abs(prediction_continuous - target))),
        spearman_rho=None if not np.isfinite(rho) else float(rho),
        under_prediction_rate=float(np.mean(prediction < target)),
        over_prediction_rate=float(np.mean(prediction > target)),
        coarse_accuracy=float(np.mean(prediction_coarse == target_coarse)),
        coarse_macro_f1=macro_f1(target_coarse, prediction_coarse),
        coarse_under_prediction_rate=float(np.mean(prediction_coarse < target_coarse)),
        coarse_over_prediction_rate=float(np.mean(prediction_coarse > target_coarse)),
        mean_predicted_n=float(np.mean(prediction)),
        mean_target_n=float(np.mean(target)),
    )


def load_states(action_root: Path, video_root: Path):
    states = []
    for action_metadata_path in sorted((action_root / "metadata").glob("*.json")):
        action_metadata = json.loads(action_metadata_path.read_text())
        identity = action_metadata["state_id"]
        video_metadata = json.loads((video_root / "metadata" / f"{identity}.json").read_text())
        if video_metadata["state_id"] != identity:
            raise AssertionError(identity)
        with np.load(action_metadata["feature_file"], allow_pickle=False) as action_arrays:
            action = action_arrays["action_pooled"].copy().astype(np.float64)
            velocity = action_arrays["first_velocity_stats"].copy().astype(np.float64)
            proprio = action_arrays["normalized_proprio"].copy().astype(np.float64).reshape(-1)
        with np.load(video_metadata["feature_file"], allow_pickle=False) as video_arrays:
            video = video_arrays["pooled"].copy().astype(np.float64)
        if action.shape != (5, 1024) or velocity.shape != (4, 7) or video.shape != (5, 3, 3072):
            raise AssertionError(f"Feature shape mismatch: {identity}")
        labels = {float(key): int(value) for key, value in action_metadata["labels"].items()}
        if labels != {float(key): int(value) for key, value in video_metadata["labels"].items()}:
            raise AssertionError(f"Label mismatch: {identity}")
        row = dict(
            state_id=identity, suite_name=action_metadata["suite_name"],
            task_id=int(action_metadata["task_id"]), episode_id=int(action_metadata["episode_id"]),
            control_chunk_index=int(action_metadata["control_chunk_index"]),
            nstar=labels[PRIMARY_TOLERANCE], proprio=proprio,
            action_velocity_stats=velocity.reshape(-1),
        )
        video_layer_index = {layer: index for index, layer in enumerate(video_metadata["feature_layers"])}
        video_rep_index = {
            name: index for index, name in enumerate(video_metadata["feature_representations"])
        }
        selected_video = []
        for layer, representation in VIDEO_SELECTION:
            vector = video[video_layer_index[layer], video_rep_index[representation]]
            row[f"video_l{layer}_{representation}"] = vector
            selected_video.append(vector)
        row["video_selected_concat"] = np.concatenate(selected_video)
        for index, layer in enumerate(ACTION_FEATURE_LAYERS):
            row[f"action_l{layer}_hidden"] = action[index]
        row["action_layers_concat"] = action.reshape(-1)
        row["video_action_concat"] = np.concatenate(
            [row["video_selected_concat"], row["action_layers_concat"]]
        )
        states.append(row)
    if len(states) != 295 or len({row["state_id"] for row in states}) != 295:
        raise ValueError(f"Expected 295 unique states, got {len(states)}")
    if len({task_key(row) for row in states}) != 12:
        raise ValueError("Expected 12 task groups")
    return states


def feature_catalog():
    result = [
        dict(name="fixed_train_median", family="fixed", main=True, learned=False),
        dict(name="fixed_n10", family="fixed", main=False, learned=False),
        dict(name="proprio", family="proprio", main=True, learned=True),
        dict(name="video_selected_concat", family="video", main=True, learned=True),
        dict(name="action_layers_concat", family="action", main=True, learned=True),
        dict(name="video_action_concat", family="combined", main=True, learned=True),
        dict(name="action_velocity_stats", family="action_velocity", main=False, learned=True),
    ]
    result.extend(
        dict(name=f"video_l{layer}_{representation}", family="video_layer", main=False, learned=True)
        for layer, representation in VIDEO_SELECTION
    )
    result.extend(
        dict(name=f"action_l{layer}_hidden", family="action_layer", main=False, learned=True)
        for layer in ACTION_FEATURE_LAYERS
    )
    return result


def evaluate(states):
    target = np.asarray([row["nstar"] for row in states], dtype=float)
    groups = np.asarray([task_key(row) for row in states])
    tasks = sorted(set(groups))
    all_predictions, fold_rows, aggregate_rows, task_rows = [], [], [], []
    for feature in feature_catalog():
        name = feature["name"]
        oof = np.empty(len(states), dtype=np.float64)
        matrix = None
        if feature["learned"]:
            matrix = np.stack([row[name] for row in states], axis=0)
            if not np.isfinite(matrix).all():
                raise ValueError(f"Non-finite feature values: {name}")
        for held_out_task in tasks:
            test_mask = groups == held_out_task
            train_mask = ~test_mask
            if feature["learned"]:
                alpha, inner_errors = choose_alpha(
                    matrix[train_mask], target[train_mask], groups[train_mask]
                )
                prediction = ridge_predict(
                    matrix[train_mask], target[train_mask], matrix[test_mask], alpha
                )
            elif name == "fixed_train_median":
                alpha, inner_errors = None, {}
                prediction = np.full(test_mask.sum(), np.median(target[train_mask]))
            else:
                alpha, inner_errors = None, {}
                prediction = np.full(test_mask.sum(), 10.0)
            oof[test_mask] = prediction
            metrics = prediction_metrics(target[test_mask], prediction)
            fold_rows.append(dict(
                feature=name, family=feature["family"], held_out_task=held_out_task,
                train_tasks=11, train_states=int(train_mask.sum()), test_states=int(test_mask.sum()),
                selected_alpha=alpha,
                inner_alpha_mae=json.dumps(inner_errors, sort_keys=True),
                **metrics,
            ))
        aggregate = prediction_metrics(target, oof)
        selected_folds = [row for row in fold_rows if row["feature"] == name]
        macro_fields = (
            "exact_accuracy", "mean_absolute_n_error", "spearman_rho",
            "under_prediction_rate", "over_prediction_rate", "coarse_accuracy", "coarse_macro_f1",
        )
        for field in macro_fields:
            values = [row[field] for row in selected_folds if row[field] is not None]
            aggregate[f"task_macro_{field}"] = None if not values else float(np.mean(values))
        aggregate_rows.append(dict(
            feature=name, family=feature["family"], main=feature["main"],
            outer_folds=12, split="leave_one_task_out", **aggregate,
        ))
        for fold in selected_folds:
            task_rows.append(fold)
        rounded = rounded_n(oof)
        coarse = coarse_class(rounded)
        for index, row in enumerate(states):
            all_predictions.append(dict(
                feature=name, family=feature["family"], state_id=row["state_id"],
                suite_name=row["suite_name"], task_id=row["task_id"],
                episode_id=row["episode_id"], control_chunk_index=row["control_chunk_index"],
                held_out_task=groups[index], target_nstar=int(target[index]),
                prediction_continuous=float(oof[index]), prediction_n=int(rounded[index]),
                target_coarse=int(coarse_class([target[index]])[0]),
                prediction_coarse=int(coarse[index]),
            ))
    return all_predictions, fold_rows, aggregate_rows, task_rows


def bootstrap_task_difference(folds, left, right, field, seed=20260913):
    by_feature = defaultdict(dict)
    for row in folds:
        by_feature[row["feature"]][row["held_out_task"]] = row[field]
    tasks = sorted(set(by_feature[left]) & set(by_feature[right]))
    differences = np.asarray([
        by_feature[left][task] - by_feature[right][task] for task in tasks
    ], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(differences, size=(BOOTSTRAP_DRAWS, len(differences)), replace=True).mean(axis=1)
    return dict(
        left=left, right=right, metric=field, tasks=len(tasks),
        tasks_left_better=int(np.sum(differences < 0)),
        tasks_tied=int(np.sum(differences == 0)),
        tasks_left_worse=int(np.sum(differences > 0)),
        mean_difference=float(differences.mean()),
        bootstrap_low=float(np.quantile(draws, 0.025)),
        bootstrap_high=float(np.quantile(draws, 0.975)),
    )


def plot_results(output, aggregate, folds, predictions):
    main_names = [
        "fixed_train_median", "proprio", "video_selected_concat",
        "action_layers_concat", "video_action_concat",
    ]
    lookup = {row["feature"]: row for row in aggregate}
    labels = [name.replace("_selected_concat", "").replace("_layers_concat", "") for name in main_names]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    fields = (
        ("mean_absolute_n_error", "MAE (lower)"),
        ("spearman_rho", "Spearman rho"),
        ("under_prediction_rate", "under-prediction"),
        ("coarse_accuracy", "coarse accuracy"),
    )
    for axis, (field, title) in zip(axes, fields):
        raw_values = [lookup[name][field] for name in main_names]
        values = [0.0 if value is None else value for value in raw_values]
        bars = axis.bar(range(len(main_names)), values)
        for bar, value in zip(bars, raw_values):
            if value is None:
                axis.text(
                    bar.get_x() + bar.get_width() / 2, 0.0, "NA",
                    ha="center", va="bottom", fontsize=8,
                )
        axis.set_xticks(range(len(main_names)), labels, rotation=35, ha="right")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle("Leave-one-task-out current-feature linear probes (delta=.01)")
    fig.tight_layout()
    fig.savefig(output / "main_probe_metrics.png", dpi=180)
    plt.close(fig)

    pred_groups = defaultdict(list)
    for row in predictions:
        if row["feature"] in ("proprio", "video_selected_concat", "action_layers_concat"):
            pred_groups[row["feature"]].append(row)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    for axis, name in zip(axes, ("proprio", "video_selected_concat", "action_layers_concat")):
        selected = pred_groups[name]
        axis.scatter(
            [row["target_nstar"] for row in selected],
            [row["prediction_continuous"] for row in selected], s=14, alpha=0.55,
        )
        axis.plot([1, 10], [1, 10], color="black", lw=0.8)
        axis.set(title=name, xlabel="target N*", ylabel="held-out prediction", xlim=(1, 10), ylim=(1, 10))
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "held_out_prediction_scatter.png", dpi=180)
    plt.close(fig)

    task_names = sorted({row["held_out_task"] for row in folds})
    fold_lookup = {(row["feature"], row["held_out_task"]): row for row in folds}
    series = ("fixed_train_median", "proprio", "video_selected_concat", "action_layers_concat")
    x = np.arange(len(task_names))
    fig, axis = plt.subplots(figsize=(14, 5))
    width = 0.2
    for offset, name in enumerate(series):
        axis.bar(
            x + (offset - 1.5) * width,
            [fold_lookup[(name, task)]["mean_absolute_n_error"] for task in task_names],
            width=width, label=name,
        )
    axis.set_xticks(x, task_names, rotation=38, ha="right")
    axis.set(ylabel="held-out-task MAE", title="Cross-task transfer by held-out LIBERO task")
    axis.legend(fontsize=8)
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "per_task_mae.png", dpi=180)
    plt.close(fig)


def render_report(output, aggregate, folds, comparisons, label_distribution):
    lookup = {row["feature"]: row for row in aggregate}
    video = lookup["video_selected_concat"]
    action = lookup["action_layers_concat"]
    proprio = lookup["proprio"]
    fixed = lookup["fixed_train_median"]
    combined = lookup["video_action_concat"]
    action_minus_video = next(
        row for row in comparisons
        if row["left"] == "action_layers_concat" and row["right"] == "video_selected_concat"
    )
    video_minus_fixed = next(
        row for row in comparisons
        if row["left"] == "video_selected_concat" and row["right"] == "fixed_train_median"
    )
    action_minus_fixed = next(
        row for row in comparisons
        if row["left"] == "action_layers_concat" and row["right"] == "fixed_train_median"
    )
    def format_rho(row):
        value = row["spearman_rho"]
        return "NA" if value is None else f"{value:.3f}"

    lines = [
        "# Current Video / first Action feature to N* audit", "",
        "## Protocol", "",
        "All reported predictions are out-of-task: each of 12 folds holds out one complete `(suite, task_id)` group, including all of its episodes and states. Standardization and three-fold inner task CV for ridge alpha are fit only on the other 11 tasks. There is no random state split.",
        "The target is the unchanged Experiment-C N* at delta=.01. No NFE oracle was rerun. Current Video-DiT vectors are absolute current-state representations, not temporal drift. First Action-DiT vectors come from the normal NFE10 sampler's first sigma=1 forward using the saved baseline Gaussian noise.", "",
        "## Main held-out-task results", "",
        "| feature | exact acc | N MAE | Spearman | under | over | coarse acc | coarse macro-F1 | task-macro MAE |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("fixed_train_median", "fixed_n10", "proprio", "video_selected_concat", "action_layers_concat", "video_action_concat"):
        row = lookup[name]
        rho = "NA" if row["spearman_rho"] is None else f"{row['spearman_rho']:.3f}"
        lines.append(
            f"| {name} | {row['exact_accuracy']:.3f} | {row['mean_absolute_n_error']:.3f} | {rho} | "
            f"{row['under_prediction_rate']:.3f} | {row['over_prediction_rate']:.3f} | "
            f"{row['coarse_accuracy']:.3f} | {row['coarse_macro_f1']:.3f} | "
            f"{row['task_macro_mean_absolute_n_error']:.3f} |"
        )
    lines += ["", "## Main questions", "",
              f"**Q1 — yes, moderately useful:** current Video-DiT reaches held-out-task MAE {video['mean_absolute_n_error']:.3f} and Spearman rho {format_rho(video)}, versus fixed-median MAE {fixed['mean_absolute_n_error']:.3f} and proprio MAE {proprio['mean_absolute_n_error']:.3f}. It beats fixed median on {video_minus_fixed['tasks_left_better']}/12 tasks ({video_minus_fixed['tasks_tied']} tie), although exact accuracy {video['exact_accuracy']:.3f} and coarse accuracy {video['coarse_accuracy']:.3f} do not exceed every fixed-baseline metric.",
              f"**Q2 — yes, Action-DiT is substantially stronger:** first Action-DiT has MAE {action['mean_absolute_n_error']:.3f}, rho {format_rho(action)}, exact accuracy {action['exact_accuracy']:.3f}, and coarse accuracy {action['coarse_accuracy']:.3f}. Action beats Video on {action_minus_video['tasks_left_better']}/12 tasks; mean paired MAE difference is {action_minus_video['mean_difference']:.3f}, with task-bootstrap interval [{action_minus_video['bootstrap_low']:.3f}, {action_minus_video['bootstrap_high']:.3f}] (negative favors Action).",
              f"**Q3 — yes, with imperfect transfer:** every reported prediction is for a completely unseen task. Video beats fixed median on {video_minus_fixed['tasks_left_better']}/12 tasks and Action beats it on {action_minus_fixed['tasks_left_better']}/12 tasks ({action_minus_fixed['tasks_tied']} tie). The combined probe has MAE {combined['mean_absolute_n_error']:.3f} and rho {format_rho(combined)}, but does not improve on Action alone.",
              f"**Q4 — yes for continued lightweight offline selector work, no for deployment yet:** Action's rank/MAE/coarse signal and task consistency justify a lightweight selector prototype, but its {action['under_prediction_rate']:.3f} under-prediction rate is too high to justify an adaptive proper-N sampler without a conservative decision rule and a separate held-out validation set. This audit does not implement either.", "",
              "## Feature definitions", "",
              "The predeclared current Video probe concatenates layer-14 V mean, layer-22 V mean, and layer-29 post-hidden mean, selected from the prior drift audit without using the current prediction labels. Individual vectors are also reported. The Action probe concatenates post-hidden token means from structural quintiles 0, 7, 14, 22, and 29 at the first sigma=1 forward. First-velocity summary statistics are a secondary diagnostic. No full token tensor is stored.", "",
              f"Primary N* distribution: `{json.dumps(label_distribution, sort_keys=True)}`.", "",
              "![Main probe metrics](main_probe_metrics.png)", "",
              "![Held-out predictions](held_out_prediction_scatter.png)", "",
              "![Per-task MAE](per_task_mae.png)", "",
              "## Limitations", "",
              "There are only 12 task groups, and the same checkpoint/noise realization is used throughout. Inner task CV reduces tuning leakage but cannot create task diversity. Ridge is deliberately lightweight; failure does not prove the representations contain no nonlinear signal. Conversely, exploratory individual-layer comparisons are not corrected as confirmatory discoveries.",
              "N* measures agreement with the NFE10 policy output, not task success or ground-truth action quality. Under-prediction is reported but no safety threshold or adaptive policy is tested.", "",
              "Artifacts: `predictions.csv`, `fold_metrics.csv`, `aggregate_metrics.csv`, `task_metrics.csv`, `comparisons.json`, `summary.json`, and `verification.json`.", ""]
    (output / "REPORT.md").write_text("\n".join(lines))


def analyze(action_root: Path, video_root: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    states = load_states(action_root, video_root)
    predictions, folds, aggregate, task_rows = evaluate(states)
    comparisons = [
        bootstrap_task_difference(folds, left, right, "mean_absolute_n_error", seed=20260913 + index)
        for index, (left, right) in enumerate((
            ("action_layers_concat", "video_selected_concat"),
            ("video_selected_concat", "fixed_train_median"),
            ("action_layers_concat", "fixed_train_median"),
            ("video_selected_concat", "proprio"),
            ("action_layers_concat", "proprio"),
            ("video_action_concat", "action_layers_concat"),
        ))
    ]
    _write_csv(output / "predictions.csv", predictions)
    _write_csv(output / "fold_metrics.csv", folds)
    _write_csv(output / "task_metrics.csv", task_rows)
    _write_csv(output / "aggregate_metrics.csv", aggregate)
    write_json(output / "comparisons.json", comparisons)
    label_distribution = {str(key): value for key, value in sorted(Counter(row["nstar"] for row in states).items())}
    lookup = {row["feature"]: row for row in aggregate}
    comparison_lookup = {(row["left"], row["right"]): row for row in comparisons}
    action_vs_video = comparison_lookup[("action_layers_concat", "video_selected_concat")]
    video_vs_fixed = comparison_lookup[("video_selected_concat", "fixed_train_median")]
    action_vs_fixed = comparison_lookup[("action_layers_concat", "fixed_train_median")]
    machine = dict(
        states=295, tasks=12, split="leave_one_task_out", inner_split="three_fold_task_cv",
        primary_tolerance=PRIMARY_TOLERANCE, ridge_alphas=RIDGE_ALPHAS,
        video_selection=VIDEO_SELECTION, action_layers=ACTION_FEATURE_LAYERS,
        label_distribution=label_distribution,
        main_results={name: lookup[name] for name in (
            "fixed_train_median", "fixed_n10", "proprio", "video_selected_concat",
            "action_layers_concat", "video_action_concat",
        )},
        comparisons=comparisons,
        conclusions=dict(
            q1_current_video_useful=True,
            q1_strength="moderate",
            q2_action_substantially_stronger=True,
            q3_held_out_task_transfer=True,
            q3_transfer_caveat="imperfect_across_12_tasks",
            q4_lightweight_offline_selector_justified=True,
            q4_adaptive_sampler_deployment_justified=False,
            video_tasks_better_than_fixed=video_vs_fixed["tasks_left_better"],
            action_tasks_better_than_fixed=action_vs_fixed["tasks_left_better"],
            action_tasks_better_than_video=action_vs_video["tasks_left_better"],
            action_under_prediction_rate=lookup["action_layers_concat"]["under_prediction_rate"],
        ),
        no_random_state_split=True, no_oracle_rerun=True,
        no_adaptive_sampler_implemented=True, no_policy_weight_updates=True,
    )
    write_json(output / "summary.json", machine)
    plot_results(output, aggregate, folds, predictions)
    render_report(output, aggregate, folds, comparisons, label_distribution)
    return machine


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action-features", type=Path, required=True)
    parser.add_argument("--video-features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.action_features, args.video_features, args.output), indent=2))
