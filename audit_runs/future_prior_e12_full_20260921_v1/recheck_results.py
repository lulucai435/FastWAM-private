"""Read-only C0 raw-plan/statistical recheck. Prints evidence; never rewrites worker artifacts.

No GPU model is rerun. Decoder/feature provenance relies on frozen verified
code and the worker's measured decoder trace, not an independent model replay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
SUBMISSION = json.loads((HERE / "submission.json").read_text())
SOURCE = Path(SUBMISSION["source_snapshot"])
sys.path[:0] = [str(SOURCE), str(SOURCE / "src")]
from experiments.libero.build_future_prior_residuals import read_verified_plan
from experiments.libero.future_prior_collection import file_sha256
from streaming_loader import load_verified
from experiments.libero.run_future_prior_e12_pipeline import verify_outputs
from experiments.libero.verify_future_prior_gate import manifest_files


def correlation(x, y):
    if len(x) < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def classification(residual, error):
    score, labels = -np.asarray(residual), np.asarray(error) < .1
    pos, neg = score[labels], score[~labels]
    if not len(pos) or not len(neg):
        return None, None
    comparisons = pos[:, None] - neg[None, :]
    auc = float(np.mean((comparisons > 0) + .5 * (comparisons == 0)))
    ap, previous_recall = 0., 0.
    for threshold in np.unique(score)[::-1]:
        selected = score >= threshold
        true_positive = int(labels[selected].sum())
        recall = true_positive / len(pos)
        ap += (recall - previous_recall) * true_positive / int(selected.sum())
        previous_recall = recall
    return auc, float(ap)


def close(actual, expected, name):
    if expected is None:
        if actual is not None:
            raise ValueError(f"Expected undefined {name}")
    elif actual is None or not np.isclose(actual, expected, atol=1e-10, rtol=1e-10):
        raise ValueError(f"Mismatch {name}: {actual} vs {expected}")


def check_metric(record, values, errors, tasks):
    close(record["spearman"], correlation(values, errors), "rho")
    auc, ap = classification(values, errors)
    close(record["auroc_reliable"], auc, "AUROC")
    close(record["auprc_average_precision_reliable"], ap, "AP")
    close(record["reliable_fraction"], float(np.mean(errors < .1)), "class fraction")
    a, b = np.asarray(values).copy(), np.asarray(errors).copy()
    for task in np.unique(tasks):
        mask = tasks == task
        a[mask] -= a[mask].mean()
        b[mask] -= b[mask].mean()
        sub = record["per_task"][task]
        close(sub["spearman"], correlation(values[mask], errors[mask]), "task rho")
        task_auc, task_ap = classification(values[mask], errors[mask])
        close(sub["auroc_reliable"], task_auc, "task AUROC")
        close(sub["auprc_average_precision_reliable"], task_ap, "task AP")
    close(record["task_demeaned_spearman"], correlation(a, b), "task-demeaned rho")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("pilot", "full"), required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    source, _ = manifest_files(SOURCE / "SOURCE_MANIFEST.json", verify_root=SOURCE)
    if source["content_sha256"] != SUBMISSION["source_sha256"]:
        raise ValueError("Source changed")
    tasks = [("libero_10", 0)] if args.phase == "pilot" else [(suite, task) for suite in
        ("libero_10", "libero_goal", "libero_object", "libero_spatial") for task in range(3)]
    trials = 1 if args.phase == "pilot" else 3
    gate = verify_outputs(output, tasks, trials)
    marker = json.loads((output / ("PILOT_COMPLETE.json" if args.phase == "pilot" else "FULL_PIPELINE_COMPLETE.json")).read_text())
    if marker["artifacts"] != gate["artifacts"] or marker["source_sha256"] != source["content_sha256"]:
        raise ValueError("Pipeline marker not bound to source/artifacts")
    summary = json.loads((output / "analysis/summary.json").read_text())
    manifest, residuals, drifts, representations = load_verified(output / "residuals")
    print("LOADED_VERIFIED_REPRESENTATIONS", flush=True)
    indexing = json.loads((output / "residuals/DECODER_INDEXING.json").read_text())
    expected_chunks = [{"first_chunk": True, "input_latent_frames": 1, "output_frames": 1},
                       {"first_chunk": False, "input_latent_frames": 1, "output_frames": 4}]
    if indexing["chunks"] != expected_chunks or indexing["decoder_class"] != "VideoVAE38_":
        raise ValueError("Not the expected measured native decoder")
    for key in ("passed", "observation_frame_bitwise_prefix_invariant", "future_slot_changes_future_not_observation", "cache_reset_bitwise_replay"):
        if indexing[key] is not True:
            raise ValueError("Decoder verification failed")
    transitions = manifest["transition_files"]
    labels, full_labels, seen = [], [], set()
    float64_label_max_abs = 0.0
    for ep_path in sorted((output / "collection/future_prior_e12").glob("*/task*/episode*/episode.json")):
        ep = json.loads(ep_path.read_text())
        identity = (ep["suite"], ep["task"], ep["episode"])
        if identity in seen:
            raise ValueError("Duplicate raw episode")
        seen.add(identity)
        print(f"VERIFY_RAW {identity}", flush=True)
        records = ep["plans"]
        arrays = [read_verified_plan(ep_path.parent, p, execution_steps=12) for p in records]
        for index, (old, new) in enumerate(zip(arrays, arrays[1:]), 1):
            if records[index]["env_step"] - records[index-1]["env_step"] != 12:
                raise ValueError("Not E12")
            for cam in ("image", "wrist_image"):
                np.testing.assert_array_equal(old[f"frames_{cam}"][-1], new[f"frames_{cam}"][0])
            first = old["normalized_action"].astype(np.float64)
            second = new["normalized_action"].astype(np.float64)
            k4 = float(np.sqrt(np.mean((first[12:16] - second[:4]) ** 2)))
            full = float(np.sqrt(np.mean((first[12:32] - second[:20]) ** 2)))
            row = transitions[len(labels)]
            if (row["suite"], row["task"], row["episode"], row["transition_idx"]) != (*identity, index):
                raise ValueError("Source-transition order/binding changed")
            # The established producer labels are float32, not float64.
            # Demand exact reproduction in their declared dtype, and separately
            # measure the independent float64 cross-check (including class labels).
            difference32 = old["normalized_action"][12:] - new["normalized_action"][:20]
            k4_32 = float(np.sqrt(np.mean(difference32[:4] ** 2)))
            full_32 = float(np.sqrt(np.mean(difference32 ** 2)))
            if row["action_tail_rmse_K4"] != k4_32 or row["action_tail_rmse_full20"] != full_32:
                raise ValueError("Raw float32 labels do not reproduce exactly")
            np.testing.assert_allclose([k4_32, full_32], [k4, full], rtol=5e-7, atol=1e-8)
            if (k4_32 < .1) != (k4 < .1):
                raise ValueError("Float64 recheck changes reliability classification")
            float64_label_max_abs = max(float64_label_max_abs, abs(k4_32-k4), abs(full_32-full))
            labels.append(k4_32)
            full_labels.append(full_32)
    if seen != {(suite, task, ep) for suite, task in tasks for ep in range(trials)} or len(labels) != len(transitions):
        raise ValueError("Raw episode coverage mismatch")
    errors, full = np.array(labels), np.array(full_labels)
    groups = np.array([f"{r['suite']}/task{r['task']}" for r in transitions])
    n = len(errors)
    for rep in ("rgb", "vae"):
        data = summary["representations"][rep]
        seeds = residuals[rep]
        for col, signal in enumerate(("R4", "R8", "R12", "R4_12")):
            mean = seeds[:, :, col].mean(axis=1)
            record = data["metrics"][signal]
            check_metric(record, mean, errors, groups)
            check_metric(record["matching_drift"], drifts[rep][:, col], errors, groups)
            close(record["full20_spearman"], correlation(mean, full), "full20 rho")
            check_metric(record["seed0"], seeds[:, 0, col], errors, groups)
            stability = record["seed_stability"]
            for seed in range(4):
                check_metric(stability["single_seed_metrics"][str(seed)], seeds[:, seed, col], errors, groups)
                close(stability["seed_vs_mean_spearman"][str(seed)], correlation(seeds[:, seed, col], mean), "seed vs M4")
            for a in range(4):
                for b in range(a+1, 4):
                    close(stability["pairwise_seed_spearman"][f"{a}:{b}"], correlation(seeds[:, a, col], seeds[:, b, col]), "seed pair")
        with np.load(output / "analysis" / data["pairwise_distances_file"], allow_pickle=False) as archive:
            pairwise = archive["distances"]
        # Independent direct-subtraction distances, not the producer's norm/dot identity.
        # Verify every pair actually used in a saved derangement; cache repeated pairs.
        checked = set()
        for scope in ("global", "within_task"):
            for run_index, run in enumerate(data["wrong_future_pairing"][scope]["runs"]):
                print(f"VERIFY_WRONG_PAIRS {rep} {scope} {run_index}", flush=True)
                mapping = np.array(run["mapping"])
                if len(set(mapping)) != n or np.any(mapping == np.arange(n)):
                    raise ValueError("Not a derangement")
                if scope == "within_task" and np.any(groups != groups[mapping]):
                    raise ValueError("Cross-task donor in within-task control")
                values = []
                for i, j in enumerate(mapping):
                    if (i, int(j)) not in checked:
                        target = representations[rep]["realized"][j].astype(np.float64)
                        pred = representations[rep]["predictions"][i].astype(np.float64)
                        distances = np.sqrt(np.mean((pred - target[None]).reshape(4, 3, -1) ** 2, axis=-1))
                        distances = np.concatenate((distances, distances.mean(axis=1, keepdims=True)), axis=1)
                        np.testing.assert_allclose(pairwise[i, :, j], distances, atol=1e-7, rtol=1e-9)
                        checked.add((i, int(j)))
                    values.append(pairwise[i, :, j].mean(axis=0))
                values = np.stack(values)
                for col, signal in enumerate(("R4", "R8", "R12", "R4_12")):
                    check_metric(run["metrics"][signal], values[:, col], errors, groups)
    result = {"recheck_passed": True, "phase": args.phase, "episodes": len(seen), "transitions": n,
        "source_sha256": source["content_sha256"], "artifact_hashes": gate["artifacts"],
        "raw_labels_and_endpoint_alignment": True, "independent_rank_auc_ap": True,
        "float32_labels_reproduced_exactly": True, "float64_label_max_abs_difference": float64_label_max_abs,
        "float64_threshold_classification_identical": True,
        "all_used_mismatched_pairs_directly_recomputed": True, "gpu_models_rerun": False,
        "scientific_conclusion_reviewed": False, "experiment_C0_complete": False}
    (HERE / "NUMERICAL_RECHECK.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
