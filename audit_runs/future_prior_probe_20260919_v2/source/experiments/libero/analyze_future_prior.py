"""Descriptive future-residual audit; no classifier, selector, or policy changes."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.libero.future_prior_collection import file_sha256, write_json
from experiments.libero.build_future_prior_residuals import residual_metrics

METRICS = ("R_l2", "R_cos", "R_rel")
PERMUTATIONS = 128
PERMUTATION_SEED = 20260919


def rho(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if x.size < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return None
    return float(spearmanr(x, y).statistic)


def demean(values, groups):
    result = np.asarray(values, dtype=np.float64).copy()
    for group in np.unique(groups):
        selected = groups == group
        result[selected] -= result[selected].mean()
    return result


def ranking_metrics(residual, error):
    reliable = np.asarray(error) < 0.1
    # Low residual means reliable. No threshold fitting or score reversal search.
    score = -np.asarray(residual)
    positive, negative = int(reliable.sum()), int((~reliable).sum())
    auc = ap = None
    if positive and negative:
        auc = float((rankdata(score)[reliable].sum() - positive * (positive + 1) / 2) / (positive * negative))
        order = np.argsort(-score, kind="stable")
        labels, sorted_score = reliable[order], score[order]
        # Evaluate only after complete tied-score groups, never arbitrary tie order.
        ends = np.r_[np.flatnonzero(np.diff(sorted_score)), len(score) - 1]
        tp = np.cumsum(labels)[ends]
        ap = float(np.sum(np.diff(np.r_[0, tp]) / positive * (tp / (ends + 1))))
    return {"spearman": rho(residual, error), "reliable_fraction": float(reliable.mean()),
            "auroc_reliable": auc, "auprc_average_precision_reliable": ap,
            "classification_note": "score=-R; AP (non-interpolated), not trapezoidal PR area; undefined for one class"}


def derangement(groups, rng):
    """Never pair a prediction with its own GT; optionally preserve task identity."""
    groups = np.asarray(groups)
    mapping = np.arange(groups.size)
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        if indices.size < 2:
            raise ValueError("Mismatched-future control needs at least two transitions per group")
        # A random cycle guarantees no fixed point, including groups of size two.
        order = rng.permutation(indices)
        mapping[order] = np.roll(order, 1)
    if np.any(mapping == np.arange(groups.size)) or np.unique(mapping).size != groups.size:
        raise AssertionError("Not a bijective derangement")
    return mapping


def histogram_mi(x, y, *, bins=8):
    """Fixed, untuned quantile-bin empirical MI in nats (bias shown by shuffles)."""
    edges_x = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
    edges_y = np.unique(np.quantile(y, np.linspace(0, 1, bins + 1)))
    if len(edges_x) < 2 or len(edges_y) < 2:
        return 0.0
    counts = np.histogram2d(x, y, bins=[edges_x, edges_y])[0]
    joint = counts / counts.sum()
    independent = joint.sum(axis=1, keepdims=True) * joint.sum(axis=0, keepdims=True)
    nonzero = joint > 0
    return float(np.sum(joint[nonzero] * np.log(joint[nonzero] / independent[nonzero])))


def mutual_information_baseline(x, y, groups, *, permutations=PERMUTATIONS):
    x, y, groups = np.asarray(x), np.asarray(y), np.asarray(groups)
    if len(x) < 5 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return {"mi_nats": None, "reason": "insufficient or constant observations"}

    def mi(target):
        return histogram_mi(x, target)

    observed = mi(y)
    rng = np.random.default_rng(PERMUTATION_SEED)
    global_null, within_task_null = [], []
    for _ in range(permutations):
        global_null.append(mi(rng.permutation(y)))
        shuffled = y.copy()
        for group in np.unique(groups):
            select = np.flatnonzero(groups == group)
            shuffled[select] = rng.permutation(y[select])
        within_task_null.append(mi(shuffled))
    return {"mi_nats": observed, "estimator": "empirical histogram MI in nats; 8 quantile bins per variable, untuned; tied edges merged",
            "permutations": permutations,
            "global_shuffle_mean": float(np.mean(global_null)),
            "global_shuffle_q95": float(np.quantile(global_null, 0.95)),
            "within_task_shuffle_mean": float(np.mean(within_task_null)),
            "within_task_shuffle_q95": float(np.quantile(within_task_null, 0.95)),
            "global_shuffle_values": global_null, "within_task_shuffle_values": within_task_null,
            "interpretation": "descriptive shuffle baselines, not iid p-values; adjacent transitions are dependent"}


def partial_rank_correlation(residual, error, drift, tasks):
    # Descriptive nuisance projection only, not a learned reliability classifier.
    categories = np.unique(tasks)
    design = np.column_stack([np.ones(len(tasks)), rankdata(drift)]
                             + [(tasks == task).astype(float) for task in categories[1:]])
    if len(tasks) <= np.linalg.matrix_rank(design) + 2:
        return None
    ranked_r, ranked_e = rankdata(residual), rankdata(error)
    r = ranked_r - design @ np.linalg.lstsq(design, ranked_r, rcond=None)[0]
    e = ranked_e - design @ np.linalg.lstsq(design, ranked_e, rcond=None)[0]
    if np.std(r) < 1e-10 or np.std(e) < 1e-10:
        return None
    return float(np.corrcoef(r, e)[0, 1])


def summarize_signal(values, errors, tasks, *, permutations=PERMUTATIONS):
    return {**ranking_metrics(values, errors),
            "task_demeaned_spearman": rho(demean(values, tasks), demean(errors, tasks)),
            "per_task": {task: {"n": int(np.sum(tasks == task)),
                                **ranking_metrics(values[tasks == task], errors[tasks == task])}
                         for task in np.unique(tasks)},
            "mutual_information": mutual_information_baseline(values, errors, tasks, permutations=permutations)}


def analyze_arrays(mean_residual, by_seed, errors, full_errors, drift, tasks, *, permutations=PERMUTATIONS):
    tasks = np.asarray(tasks)
    if mean_residual.shape != (len(errors), 3) or by_seed.shape != (len(errors), 4, 3):
        raise ValueError("Expected M=4 observations of each of three residual metrics per transition")
    if not all(np.isfinite(x).all() for x in (mean_residual, by_seed, errors, full_errors, drift)):
        raise ValueError("Nonfinite analysis values")
    result = {"transitions": len(errors), "M": 4, "primary_metric": "R_l2",
              "secondary_metrics": ["R_cos", "R_rel"], "metrics": {}, "drift": {}}
    for column, name in enumerate(METRICS):
        values = mean_residual[:, column]
        result["metrics"][name] = {
            **summarize_signal(values, errors, tasks, permutations=permutations),
            "full_overlap_spearman": rho(values, full_errors),
            "partial_rank_correlation_controlling_task_and_matching_drift":
                partial_rank_correlation(values, errors, drift[:, column], tasks),
            "seed_stability": {
                "seed_vs_mean_spearman": {str(seed): rho(by_seed[:, seed, column], values) for seed in range(4)},
                "pairwise_seed_spearman": {f"{a}:{b}": rho(by_seed[:, a, column], by_seed[:, b, column])
                                           for a in range(4) for b in range(a + 1, 4)},
                "single_seed_metrics": {str(seed): ranking_metrics(by_seed[:, seed, column], errors)
                                        for seed in range(4)},
                "mean_within_transition_std": float(by_seed[:, :, column].std(axis=1).mean()),
            },
        }
        result["drift"][name.replace("R_", "drift_")] = summarize_signal(
            drift[:, column], errors, tasks, permutations=permutations)
    return result


def mismatched_controls(predictions, realized, errors, tasks, *, permutations=32):
    rng = np.random.default_rng(PERMUTATION_SEED + 1)
    result = {}
    for scope, groups in (("global", np.zeros(len(tasks), dtype=int)), ("within_task", tasks)):
        records, first_mapping = [], None
        for _ in range(permutations):
            mapping = derangement(groups, rng)
            if first_mapping is None:
                first_mapping = mapping.tolist()
            # Label e_i stays attached to source prediction i; only realized GT is mismatched.
            scores = np.empty((len(errors), 3), dtype=np.float64)
            for index, other in enumerate(mapping):
                distances = [residual_metrics(predictions[index, seed], realized[other]) for seed in range(4)]
                scores[index] = [np.mean([row[name] for row in distances]) for name in METRICS]
            records.append({name: ranking_metrics(scores[:, column], errors) for column, name in enumerate(METRICS)})
        result[scope] = {"permutations": permutations, "first_mapping": first_mapping,
                         "all_pairs_i_ne_j": True, "label_anchor": "source prediction i; target GT j",
                         "runs": records}
    return result


def load_verified_residuals(root: Path):
    manifest = json.loads((root / "RESIDUALS_COMPLETE.json").read_text())
    if manifest["schema"] != "future-prior-residuals-e16-v1" or manifest["E"] != 16 or manifest["M"] != 4:
        raise ValueError("Wrong residual protocol")
    if file_sha256(root / "transitions_by_seed.csv") != manifest["table_sha256"]:
        raise ValueError("Residual table hash mismatch")
    with (root / "transitions_by_seed.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    grouped = {}
    for row in rows:
        key = (row["suite"], int(row["task"]), int(row["episode"]), int(row["transition_idx"]))
        seed = int(row["probe_seed"])
        if seed in grouped.setdefault(key, {}):
            raise ValueError("Duplicate seed/transition")
        grouped[key][seed] = row
    ordered, predictions, realized = [], [], []
    for transition in manifest["transition_files"]:
        key = tuple(transition[field] for field in ("suite", "task", "episode", "transition_idx"))
        members = grouped.pop(key)
        if set(members) != {0, 1, 2, 3}:
            raise ValueError("Incomplete M4 group")
        path = root / transition["file"]
        if path.resolve().parent != (root / "latents").resolve() or file_sha256(path) != transition["sha256"]:
            raise ValueError("Latent artifact hash mismatch")
        with np.load(path, allow_pickle=False) as data:
            pred, gt = data["predictions"].copy(), data["realized"].copy()
        for seed in range(4):
            row = members[seed]
            for name, value in residual_metrics(pred[seed], gt).items():
                if not np.isclose(float(row[name]), value, rtol=1e-12, atol=1e-12):
                    raise ValueError("Table residual differs from saved latent")
            for field in ("action_tail_rmse_K4", "action_tail_rmse_full_overlap", "drift_l2", "drift_cos", "drift_rel"):
                if float(row[field]) != float(transition[field]):
                    raise ValueError("Seed rows do not share the same transition label/drift")
            if int(row["reliable_lt_0p1"]) != int(float(row["action_tail_rmse_K4"]) < 0.1):
                raise ValueError("Reliability label threshold changed")
        ordered.append([members[seed] for seed in range(4)])
        predictions.append(pred)
        realized.append(gt)
    if grouped or len(ordered) != manifest["transitions"] or len(rows) != 4 * len(ordered):
        raise ValueError("Table/manifest coverage mismatch")
    seeds = np.asarray([[[float(row[key]) for key in METRICS] for row in group] for group in ordered])
    errors = np.asarray([float(group[0]["action_tail_rmse_K4"]) for group in ordered])
    full = np.asarray([float(group[0]["action_tail_rmse_full_overlap"]) for group in ordered])
    drift = np.asarray([[float(group[0][key]) for key in ("drift_l2", "drift_cos", "drift_rel")] for group in ordered])
    tasks = np.asarray([f"{group[0]['suite']}/task{group[0]['task']}" for group in ordered])
    return manifest, ordered, seeds, errors, full, drift, tasks, np.stack(predictions), np.stack(realized)


def make_plots(output, mean, errors, drift, tasks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name, x, xlabel in (("future_residual_vs_tail", mean[:, 0], "Mean of 4 future R_l2"),
                             ("current_drift_vs_tail", drift[:, 0], "Current observation latent drift L2")):
        fig, ax = plt.subplots(figsize=(6, 4))
        for task in np.unique(tasks):
            mask = tasks == task
            ax.scatter(x[mask], errors[mask], s=9, alpha=0.55, label=task)
        ax.axhline(0.1, color="black", linestyle="--", linewidth=0.8)
        ax.set(xlabel=xlabel, ylabel="Aligned normalized-action RMSE K=4")
        fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=160)
        plt.close(fig)
    unique = np.unique(tasks)
    fig, axes = plt.subplots(int(np.ceil(len(unique) / 3)), 3, squeeze=False, figsize=(12, 3 * int(np.ceil(len(unique) / 3))))
    for ax, task in zip(axes.flat, unique):
        mask = tasks == task
        ax.scatter(mean[mask, 0], errors[mask], s=10, alpha=0.6)
        ax.axhline(0.1, color="black", linestyle="--", linewidth=0.8)
        ax.set(title=task, xlabel="Mean R_l2", ylabel="Tail RMSE K4")
    for ax in list(axes.flat)[len(unique):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(output / "per_task_future_residual.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--residuals", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest, rows, seeds, error, full, drift, tasks, predictions, realized = load_verified_residuals(args.residuals)
    args.output.mkdir(parents=True, exist_ok=False)
    mean = seeds.mean(axis=1)  # Mean of scalar distances, NOT distance of averaged predictions.
    summary = analyze_arrays(mean, seeds, error, full, drift, tasks)
    summary["mismatched_future"] = mismatched_controls(predictions, realized, error, tasks)
    summary["episodes"] = manifest["episodes"]
    summary["method_notes"] = [
        "E16 independent dataset; do not pool with the original 545 E10 transitions.",
        "Each transition counts once, not four times; fixed-seed mean of distances is the primary score.",
        "All three metrics and every seed reported; no post-hoc metric selection.",
        "Task-demeaning subtracts raw task means before Spearman ranking.",
        "Current drift uses cached runtime image latents; future GT uses the exact training preprocessing.",
        "Adjacent transitions are dependent; these are descriptive estimates, not iid significance tests.",
        "A pooled positive correlation alone does not establish incremental reliability or justify adaptive actions.",
    ]
    write_json(args.output / "summary.json", summary)
    with (args.output / "transitions_mean4.csv").open("x", newline="") as stream:
        fields = ["suite", "task", "episode", "transition_idx", "action_tail_rmse_K4",
                  "action_tail_rmse_full_overlap", "reliable_lt_0p1", "drift_l2", "drift_cos", "drift_rel", *METRICS]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, members in enumerate(rows):
            row = {key: members[0][key] for key in fields if key not in METRICS}
            row.update(zip(METRICS, mean[index]))
            writer.writerow(row)
    make_plots(args.output, mean, error, drift, tasks)
    lines = ["# E16 Future-residual prior reliability audit", "",
             f"{manifest['episodes']} episodes; {len(error)} consecutive transitions; four fixed probe seeds.", "",
             "Primary score: mean R_l2. Secondary scores: R_cos and R_rel. Reliable means e < 0.1; ranking score is -R.", "",
             "| Signal | Spearman | Task-demeaned | Reliable AUROC | Reliable AP |", "|---|---:|---:|---:|---:|"]
    for name, row in {**summary["metrics"], **summary["drift"]}.items():
        values = [row[key] for key in ("spearman", "task_demeaned_spearman", "auroc_reliable", "auprc_average_precision_reliable")]
        lines.append("| " + name + " | " + " | ".join("NA" if v is None else f"{v:.5f}" for v in values) + " |")
    lines += ["", "Per-task, MI/shuffle, per-seed stability, and mismatched-future results: `summary.json`.", "",
              "No classifier was trained and no action depended on a residual. These results require joint interpretation of task, drift, mismatch and seed controls; this script does not authorize adaptive use.", ""]
    (args.output / "REPORT.md").write_text("\n".join(lines))
    write_json(args.output / "ANALYSIS_COMPLETE.json", {
        "summary_sha256": file_sha256(args.output / "summary.json"),
        "source_manifest_sha256": file_sha256(args.residuals / "RESIDUALS_COMPLETE.json"),
        "transitions": len(error), "E": 16,
    })


if __name__ == "__main__":
    main()
