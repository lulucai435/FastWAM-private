"""C0 descriptive analysis, temporal comparisons, seeds, and actual wrong-future controls."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.libero.analyze_future_prior import rho, demean, ranking_metrics, derangement, partial_rank_correlation
from experiments.libero.future_prior_collection import file_sha256, write_json
from experiments.libero.future_prior_e12 import REPRESENTATIONS, SIGNALS, temporal_distances

PERMUTATION_SEED = 20260920


def summarize(values, errors, tasks):
    return {**ranking_metrics(values, errors),
            "task_demeaned_spearman": rho(demean(values, tasks), demean(errors, tasks)),
            "per_task": {str(task): {"n": int(np.sum(tasks == task)),
                                      **ranking_metrics(values[tasks == task], errors[tasks == task])}
                         for task in np.unique(tasks)}}


def pairwise_temporal_rmse(predictions, realized, *, block_size=16):
    """Compute actual d(pred_i_seed, real_j) for every timestamp, then scalar mean.

    Shape [source, seed, target, signal]. Matrix multiplication amortizes all 64
    derangements without shuffling residuals. Computation is CPU float64; saved
    float32 RGB/feature values are unchanged. No GT from a different timestamp.
    """
    predictions, realized = np.asarray(predictions), np.asarray(realized)
    n = len(realized)
    if (predictions.ndim < 4 or predictions.shape[:3] != (n, 4, 3)
            or realized.shape != (n, *predictions.shape[2:])):
        raise ValueError("Expected predictions [N,4,3,...] and realized [N,3,...]")
    if block_size < 1 or not all(np.isfinite(a).all() for a in (predictions, realized)):
        raise ValueError("Invalid distance input")
    result = np.empty((n, 4, n, 4), dtype=np.float64)
    for time in range(3):
        gt = np.asarray(realized[:, time], dtype=np.float64).reshape(n, -1)
        gt_norm = np.einsum("ij,ij->i", gt, gt)
        for seed in range(4):
            for start in range(0, n, block_size):
                stop = min(n, start + block_size)
                pred = np.asarray(predictions[start:stop, seed, time], dtype=np.float64).reshape(stop-start, -1)
                squared = np.einsum("ij,ij->i", pred, pred)[:, None] + gt_norm[None] - 2 * (pred @ gt.T)
                if np.min(squared) < -1e-8 * max(float(gt_norm.max()), 1.0):
                    raise ValueError("Numerically invalid squared distance")
                result[start:stop, seed, :, time] = np.sqrt(np.maximum(squared, 0) / gt.shape[1])
    result[:, :, :, 3] = result[:, :, :, :3].mean(axis=-1)
    return result


def mismatch_controls(pairwise, errors, tasks, *, permutations=32):
    rng = np.random.default_rng(PERMUTATION_SEED)
    result = {}
    for scope, groups in (("global", np.zeros(len(tasks), dtype=int)), ("within_task", tasks)):
        runs = []
        for _ in range(permutations):
            mapping = derangement(groups, rng)
            means = np.stack([pairwise[i, :, j].mean(axis=0) for i, j in enumerate(mapping)])
            runs.append({"mapping": mapping.tolist(), "metrics": {
                signal: summarize(means[:, col], errors, tasks) for col, signal in enumerate(SIGNALS)}})
        averages = {}
        for signal in SIGNALS:
            averages[signal] = {}
            for key in ("spearman", "task_demeaned_spearman", "auroc_reliable", "auprc_average_precision_reliable"):
                values = [run["metrics"][signal][key] for run in runs if run["metrics"][signal][key] is not None]
                averages[signal][key] = ({"mean": float(np.mean(values)), "q05": float(np.quantile(values, .05)),
                                         "q95": float(np.quantile(values, .95))} if values else None)
        result[scope] = {"permutations": permutations, "label_anchor": "e_i stays with source prediction i",
                         "actual_distances_recomputed": True, "all_pairs_i_ne_j": True,
                         "aggregate": averages, "runs": runs}
    return result


def load_verified(root):
    manifest = json.loads((root / "RESIDUALS_COMPLETE.json").read_text())
    if tuple(manifest[k] for k in ("schema", "E", "M")) != ("future-prior-residuals-e12-v1", 12, 4):
        raise ValueError("Wrong residual protocol")
    if manifest["realized_offsets"] != [0, 4, 8, 12]:
        raise ValueError("Primary data contains other timestamps")
    for key in ("no_realized_plus16", "no_complete_future_gt_latent", "no_adaptive_intervention"):
        if manifest[key] is not True:
            raise ValueError("Causality/intervention violation")
    for filename, key in (("transitions_by_seed.csv", "table_sha256"), ("DECODER_INDEXING.json", "decoder_indexing_sha256")):
        if file_sha256(root / filename) != manifest[key]:
            raise ValueError("Residual/indexing hash mismatch")
    indexing = json.loads((root / "DECODER_INDEXING.json").read_text())
    if (indexing["passed"] is not True or indexing["primary_indices"] != [1, 2, 3]
            or indexing["primary_offsets"] != [4, 8, 12] or indexing["realized_future_frames_used"] != 0):
        raise ValueError("Missing decoder indexing evidence")
    for source, digest in manifest["sources"].items():
        if file_sha256(Path(source)) != digest:
            raise ValueError(f"Changed raw source: {source}")
    with (root / "transitions_by_seed.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    grouped = {}
    for row in rows:
        key = (row["suite"], int(row["task"]), int(row["episode"]), int(row["transition_idx"]))
        seed = int(row["probe_seed"])
        if seed in grouped.setdefault(key, {}):
            raise ValueError("Duplicate seed")
        grouped[key][seed] = row
    arrays = {rep: {kind: [] for kind in ("predictions", "realized")} for rep in REPRESENTATIONS}
    residuals = {rep: [] for rep in REPRESENTATIONS}
    drifts = {rep: [] for rep in REPRESENTATIONS}
    for transition in manifest["transition_files"]:
        key = tuple(transition[k] for k in ("suite", "task", "episode", "transition_idx"))
        members = grouped.pop(key)
        if set(members) != {0, 1, 2, 3}:
            raise ValueError("Missing fixed seed")
        path = root / transition["file"]
        if path.resolve().parent != (root / "representations").resolve() or file_sha256(path) != transition["sha256"]:
            raise ValueError("Changed or escaping representation artifact")
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != {f"{rep}_{kind}" for rep in REPRESENTATIONS for kind in ("predictions", "realized", "initial")}:
                raise ValueError("Unexpected representation fields")
            for rep in REPRESENTATIONS:
                pred, gt, initial = (data[f"{rep}_{kind}"].copy() for kind in ("predictions", "realized", "initial"))
                spatial = (3, 224, 448) if rep == "rgb" else (48, 14, 28)
                if pred.shape != (4, 3, *spatial) or gt.shape != (3, *spatial) or initial.shape != spatial:
                    raise ValueError("Representation shape/timestamp mismatch")
                values = np.stack([temporal_distances(pred[seed], gt) for seed in range(4)])
                drift = temporal_distances(np.broadcast_to(initial, gt.shape), gt)
                for seed in range(4):
                    row = members[seed]
                    for col, signal in enumerate(SIGNALS):
                        if not np.isclose(float(row[f"{rep}_{signal}"]), values[seed, col], rtol=1e-12, atol=1e-12):
                            raise ValueError("Scalar residual does not match saved representation")
                        if not np.isclose(float(row[f"{rep}_drift_{signal}"]), drift[col], rtol=1e-12, atol=1e-12):
                            raise ValueError("Drift does not match saved representation")
                    for field in ("action_tail_rmse_K4", "action_tail_rmse_full20", "cached_drift_l2", "cached_drift_cos", "cached_drift_rel"):
                        if float(row[field]) != float(transition[field]):
                            raise ValueError("Seed label/drift differs from source transition")
                    if int(row["reliable_lt_0p1"]) != int(float(row["action_tail_rmse_K4"]) < .1):
                        raise ValueError("Wrong fixed threshold")
                residuals[rep].append(values)
                drifts[rep].append(drift)
                arrays[rep]["predictions"].append(pred)
                arrays[rep]["realized"].append(gt)
    if grouped or len(rows) != manifest["rows"] or len(rows) != 4 * manifest["transitions"]:
        raise ValueError("Residual coverage mismatch")
    for rep in REPRESENTATIONS:
        residuals[rep], drifts[rep] = np.stack(residuals[rep]), np.stack(drifts[rep])
        arrays[rep] = {kind: np.stack(values) for kind, values in arrays[rep].items()}
    return manifest, residuals, drifts, arrays


def plot_results(output, residuals, errors, tasks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paths = []
    for rep in REPRESENTATIONS:
        mean = residuals[rep].mean(axis=1)
        for col, signal in enumerate(SIGNALS):
            fig, ax = plt.subplots(figsize=(9, 5))
            for task in np.unique(tasks):
                mask = tasks == task
                ax.scatter(mean[mask, col], errors[mask], s=12, alpha=.65, label=task)
            ax.axhline(.1, color="black", linestyle="--", linewidth=.8)
            ax.set(xlabel=f"{rep} {signal}: mean of four scalar residuals", ylabel="E12 K4 action-tail RMSE")
            ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1, 1))
            fig.tight_layout()
            path = output / f"{rep}_{signal}_vs_tail.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            paths.append(path.name)
        for col in (2, 3):
            fig, axes = plt.subplots(4, 3, figsize=(12, 12), squeeze=False)
            for ax, task in zip(axes.flat, np.unique(tasks)):
                mask = tasks == task
                ax.scatter(mean[mask, col], errors[mask], s=12)
                ax.axhline(.1, color="black", linestyle="--", linewidth=.8)
                ax.set(title=f"{task} (n={mask.sum()})", xlabel=f"{rep} {SIGNALS[col]}", ylabel="E12 K4 RMSE")
            for ax in axes.flat[len(np.unique(tasks)):]:
                ax.set_visible(False)
            fig.tight_layout()
            path = output / f"{rep}_{SIGNALS[col]}_per_task.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            paths.append(path.name)
    return paths


def analyze(root, output):
    manifest, residuals, drifts, arrays = load_verified(root)
    output.mkdir(parents=True, exist_ok=False)
    transitions = manifest["transition_files"]
    errors = np.array([row["action_tail_rmse_K4"] for row in transitions])
    full = np.array([row["action_tail_rmse_full20"] for row in transitions])
    tasks = np.array([f"{row['suite']}/task{row['task']}" for row in transitions])
    cached_drift = np.array([row["cached_drift_l2"] for row in transitions])
    summary = {"schema": "future-prior-analysis-e12-v1", "E": 12, "M": 4,
               "episodes": manifest["episodes"], "successes": manifest["successes"],
               "success_rate": manifest["successes"] / manifest["episodes"],
               "episode_inventory": manifest["episode_inventory"], "transitions": len(errors),
               "primary_temporal_signals": ["R12", "R4_12"], "representations": {},
               "K4_mean": float(errors.mean()), "K4_median": float(np.median(errors)),
               "full20_mean": float(full.mean()), "reliable_fraction": float(np.mean(errors < .1)),
               "cached_policy_observation_drift_l2": summarize(cached_drift, errors, tasks),
               "no_adaptive_intervention": True, "no_realized_plus16": True,
               "caveats": ["Observational agreement with Full Fast-WAM is not physical safety",
                           "Adjacent transitions are dependent; pooled tasks are not equally weighted",
                           "No held-out classifier, intervention, or speedup test",
                           "Frozen VAE features are policy input features, not an optimal semantic metric"]}
    for grouping in ("task", "suite"):
        groups = {}
        for episode in manifest["episode_inventory"]:
            key = episode["suite"] + (f"/task{episode['task']}" if grouping == "task" else "")
            group = groups.setdefault(key, {"episodes": 0, "successes": 0, "failed_episode_ids": []})
            group["episodes"] += 1
            group["successes"] += int(episode["success"])
            if not episode["success"]:
                group["failed_episode_ids"].append(f"{episode['suite']}/task{episode['task']}/ep{episode['episode']}")
        for group in groups.values():
            group["success_rate"] = group["successes"] / group["episodes"]
        summary[f"success_by_{grouping}"] = groups
    for rep in REPRESENTATIONS:
        seeds, mean = residuals[rep], residuals[rep].mean(axis=1)
        metrics = {}
        for col, signal in enumerate(SIGNALS):
            metrics[signal] = {**summarize(mean[:, col], errors, tasks),
                "full20_spearman": rho(mean[:, col], full),
                "matching_drift": summarize(drifts[rep][:, col], errors, tasks),
                "partial_rank_controlling_task_and_matching_drift": partial_rank_correlation(mean[:, col], errors, drifts[rep][:, col], tasks),
                "seed0": summarize(seeds[:, 0, col], errors, tasks),
                "seed_stability": {
                    "single_seed_metrics": {str(seed): summarize(seeds[:, seed, col], errors, tasks) for seed in range(4)},
                    "seed_vs_mean_spearman": {str(seed): rho(seeds[:, seed, col], mean[:, col]) for seed in range(4)},
                    "pairwise_seed_spearman": {f"{a}:{b}": rho(seeds[:, a, col], seeds[:, b, col]) for a in range(4) for b in range(a+1, 4)},
                    "mean_within_transition_std": float(seeds[:, :, col].std(axis=1).mean())}}
        print(f"E12_PAIRWISE_START {rep}", flush=True)
        pairwise = pairwise_temporal_rmse(**arrays[rep])
        diagonal = np.stack([pairwise[i, :, i] for i in range(len(errors))])
        np.testing.assert_allclose(diagonal, seeds, atol=1e-7, rtol=1e-9)
        path = output / f"{rep}_pairwise_distances.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, distances=pairwise)
        summary["representations"][rep] = {"metrics": metrics,
            "wrong_future_pairing": mismatch_controls(pairwise, errors, tasks),
            "pairwise_distances_file": path.name, "pairwise_distances_sha256": file_sha256(path)}
    mean_rows = []
    for i, transition in enumerate(transitions):
        row = {k: transition[k] for k in ("suite", "task", "episode", "transition_idx", "episode_success", "action_tail_rmse_K4", "action_tail_rmse_full20", "reliable_lt_0p1")}
        for rep in REPRESENTATIONS:
            row.update({f"{rep}_{name}": float(residuals[rep][i, :, col].mean()) for col, name in enumerate(SIGNALS)})
        mean_rows.append(row)
    with (output / "transitions_mean4.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(mean_rows[0]))
        writer.writeheader()
        writer.writerows(mean_rows)
    plots = plot_results(output, residuals, errors, tasks)
    summary["plots"] = plots
    write_json(output / "summary.json", summary)
    report = ["# Experiment C0: E12 Partial-Future Reliability", "", "Automatically generated descriptive results; independent scientific review is still required.", "",
              f"Fixed episodes: {summary['episodes']}; successes: {summary['successes']}; SR: {summary['success_rate']:.6f}; transitions: {len(errors)}.", "",
              "| Representation | Signal | Pooled rho | Task-demeaned rho | AUROC | AP |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for rep in REPRESENTATIONS:
        for signal in SIGNALS:
            metric = summary["representations"][rep]["metrics"][signal]
            values = [metric[key] for key in ("spearman", "task_demeaned_spearman", "auroc_reliable", "auprc_average_precision_reliable")]
            report.append(f"| {rep} | {signal} | " + " | ".join("NA" if v is None else f"{v:.6f}" for v in values) + " |")
    report.extend(["", "All seeds, per-task results, drift and actual wrong-future controls are in [summary.json](summary.json).",
                   "", "No realized +16 frame or complete future GT latent enters these signals. No adaptive prior/sigma/N intervention was used.",
                   "", "No success, safety, or speedup claim can be inferred from residual correlation alone."])
    (output / "REPORT.md").write_text("\n".join(report) + "\n")
    names = ["summary.json", "REPORT.md", "transitions_mean4.csv", *plots, *(f"{r}_pairwise_distances.npz" for r in REPRESENTATIONS)]
    write_json(output / "ANALYSIS_COMPLETE.json", {"schema": "future-prior-analysis-e12-v1", "transitions": len(errors),
        "source_manifest_sha256": file_sha256(root / "RESIDUALS_COMPLETE.json"),
        "artifacts": {name: file_sha256(output / name) for name in names},
        "scientific_conclusion_reviewed": False, "experiment_C0_complete": False})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--residuals", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    analyze(args.residuals, args.output)


if __name__ == "__main__":
    main()
