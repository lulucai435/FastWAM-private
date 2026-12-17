"""Task-held-out, training-free proper-N calibration; no policy execution.

Input CSV: state_id,suite,task_id,episode_id,chunk,score,nstar.
Primary input must be the 550 delta=.01 oracle-visited states. Score extraction
and label provenance are checked separately before calling this analyzer.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")
COVERAGES = (.8, .9, .95)
MIN_ACCEPTED = 10  # Predeclared, not chosen from held-out performance.


def fit_table(scores, labels, coverage=.9, min_accepted=MIN_ACCEPTED):
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    if scores.shape != labels.shape or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid calibration arrays")
    if not np.isin(labels, range(1, 11)).all() or not 0 < coverage <= 1 or min_accepted < 1:
        raise ValueError("Invalid labels/coverage/minimum support")
    order = np.argsort(scores, kind="stable")
    scores, labels = scores[order], labels[order]
    # Only evaluate thresholds after the last member of an equal-score group.
    ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    table = []
    previous = -math.inf
    for n in range(1, 10):
        under = np.cumsum(labels > n)
        valid = [int(j) for j in ends if j + 1 >= min_accepted
                 and int(under[j]) <= (1 - coverage) * (j + 1) + 1e-12]
        j = valid[-1] if valid else None
        theta = float(scores[j]) if j is not None else -math.inf
        if theta < previous:
            raise AssertionError("Nonmonotone calibration thresholds; do not repair silently")
        previous = theta
        table.append({"n": n, "theta": theta if j is not None else None,
                      "status": "enabled" if j is not None else "disabled",
                      "accepted": j + 1 if j is not None else 0,
                      "under_count": int(under[j]) if j is not None else 0,
                      "calibration_under_rate": float(under[j] / (j + 1)) if j is not None else None})
    table.append({"n": 10, "theta": "+inf", "status": "fallback", "accepted": len(scores),
                  "under_count": 0, "calibration_under_rate": 0.0})
    return table


def allocate(scores, table):
    """Label-blind prediction; only scores and the frozen table are accepted."""
    scores = np.asarray(scores, float)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite test score")
    prediction = np.full(len(scores), 10, dtype=int)
    for row in table[:-1]:
        if row["status"] == "enabled":
            accepted = (prediction == 10) & (scores <= row["theta"])
            prediction[accepted] = row["n"]
    return prediction


def metrics(prediction, labels):
    prediction, labels = np.asarray(prediction, int), np.asarray(labels, int)
    if len(prediction) != len(labels) or not len(labels):
        raise ValueError("Empty/mismatched evaluation")
    deficit = np.maximum(labels - prediction, 0)
    under = deficit[deficit > 0]
    return {"states": len(labels), "mean_n": float(prediction.mean()),
            "oracle_mean_n": float(labels.mean()), "theoretical_nfe_reduction": float(1 - prediction.mean() / 10),
            "under_rate": float(np.mean(prediction < labels)),
            "over_rate": float(np.mean(prediction > labels)), "exact_rate": float(np.mean(prediction == labels)),
            "mean_deficit_all_states": float(deficit.mean()),
            "under_mean_deficit": float(under.mean()) if len(under) else None,
            "under_median_deficit": float(np.median(under)) if len(under) else None,
            "under_max_deficit": int(under.max()) if len(under) else 0,
            "under_fraction_deficit_ge2": float(np.mean(under >= 2)) if len(under) else None,
            "under_fraction_deficit_ge3": float(np.mean(under >= 3)) if len(under) else None}


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def balanced_splits():
    for task in range(3):
        yield f"4cal_{'ABC'[task]}", {task}
    for held in range(3):
        yield f"8cal_hold{held}", set(range(3)) - {held}


def run(rows, output, min_accepted=MIN_ACCEPTED):
    output.mkdir(parents=True, exist_ok=True)
    identities = [r["state_id"] for r in rows]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate state identifiers")
    tasks = {(r["suite"], int(r["task_id"])) for r in rows}
    if tasks != {(s, t) for s in SUITES for t in range(3)}:
        raise ValueError("Expected exactly the selected 12 tasks")
    state_metrics, predictions, task_metrics, tables, splits, macros = [], [], [], [], [], []
    cached = {}
    for split, cal_ids in balanced_splits():
        cal = [r for r in rows if int(r["task_id"]) in cal_ids]
        test = [r for r in rows if int(r["task_id"]) not in cal_ids]
        cal_tasks = sorted({(r["suite"], int(r["task_id"])) for r in cal})
        test_tasks = sorted({(r["suite"], int(r["task_id"])) for r in test})
        assert not set(cal_tasks) & set(test_tasks)
        splits.append({"split": split, "calibration_tasks": cal_tasks, "test_tasks": test_tasks,
                       "calibration_states": len(cal), "test_states": len(test), "minimum_accepted": min_accepted})
        cal_scores = [float(r["score"]) for r in cal]
        cal_labels = [int(r["nstar"]) for r in cal]
        test_scores = [float(r["score"]) for r in test]
        methods = {}
        # Freeze all calibration tables and score-only predictions before
        # accessing test labels in any evaluation function.
        for coverage in COVERAGES:
            method = f"lookup_{int(coverage * 100)}"
            table = fit_table(cal_scores, cal_labels, coverage, min_accepted)
            table_payload = {"split": split, "coverage": coverage, "calibration_tasks": cal_tasks,
                             "minimum_accepted": min_accepted, "table": table}
            # Per-N prefix coverage is not automatically the overall coverage
            # of the smallest-N mapping. Report that distinction explicitly.
            table_payload["combined_calibration_mapping_metrics"] = metrics(
                allocate(cal_scores, table), cal_labels)
            serialized = json.dumps(table_payload, sort_keys=True, allow_nan=False)
            table_hash = hashlib.sha256(serialized.encode()).hexdigest()
            table_payload["sha256"] = table_hash
            (output / f"{split}_{method}_frozen.json").write_text(json.dumps(table_payload, indent=2, allow_nan=False))
            tables.extend({"split": split, "coverage": coverage, "table_hash": table_hash, **t} for t in table)
            methods[method] = allocate(test_scores, table)
        median = int(math.ceil(float(np.median(cal_labels))))
        for n in range(1, 11):
            methods[f"fixed_{n}"] = np.full(len(test), n)
        methods["calibration_median"] = np.full(len(test), median)
        frozen_predictions = [{"state_id": r["state_id"], "method": method, "allocated_n": int(pred[i])}
                              for method, pred in methods.items() for i, r in enumerate(test)]
        write_csv(output / f"{split}_label_blind_predictions.csv", frozen_predictions)
        test_labels = np.asarray([int(r["nstar"]) for r in test])
        methods["oracle"] = test_labels.copy()  # Reference only, not a deployable method.
        for method, pred in methods.items():
            state_metrics.append({"split": split, "method": method, **metrics(pred, test_labels)})
            per_task = []
            for suite, task in test_tasks:
                mask = np.asarray([r["suite"] == suite and int(r["task_id"]) == task for r in test])
                item = {"split": split, "method": method, "suite": suite, "task_id": task,
                        **metrics(pred[mask], test_labels[mask])}
                per_task.append(item)
                task_metrics.append(item)
            macro_fields = ("mean_n", "oracle_mean_n", "theoretical_nfe_reduction", "under_rate",
                            "over_rate", "exact_rate", "mean_deficit_all_states")
            suite_means = [{k: float(np.mean([r[k] for r in per_task if r["suite"] == s])) for k in macro_fields}
                           for s in SUITES]
            for scope, group in (("task_macro", per_task), ("suite_macro", suite_means)):
                macros.append({"split": split, "method": method, "scope": scope,
                               **{k: float(np.mean([r[k] for r in group])) for k in macro_fields}})
            predictions.extend({"split": split, "method": method, "state_id": r["state_id"],
                                "suite": r["suite"], "task_id": r["task_id"], "episode_id": r["episode_id"],
                                "chunk": r["chunk"], "score": float(r["score"]), "allocated_n": int(pred[i]),
                                "nstar": int(test_labels[i]), "deficit": int(max(test_labels[i] - pred[i], 0))}
                               for i, r in enumerate(test))
            cached[(split, method)] = (test, pred.copy(), test_labels.copy())
    comparisons = []
    for held in range(3):
        for cal in sorted(set(range(3)) - {held}):
            for coverage in COVERAGES:
                method = f"lookup_{int(coverage * 100)}"
                test4, p4, y4 = cached[(f"4cal_{'ABC'[cal]}", method)]
                mask = np.asarray([int(r["task_id"]) == held for r in test4])
                test8, p8, y8 = cached[(f"8cal_hold{held}", method)]
                assert [r["state_id"] for r, accepted in zip(test4, mask) if accepted] == [r["state_id"] for r in test8]
                assert np.array_equal(y4[mask], y8)
                for size, pred in ((4, p4[mask]), (8, p8)):
                    comparisons.append({"held_task_id": held, "four_cal_task_id": cal,
                                        "coverage": coverage, "calibration_tasks": size, **metrics(pred, y8)})
    for filename, values in (("threshold_tables.csv", tables), ("heldout_metrics.csv", state_metrics),
                             ("heldout_predictions.csv", predictions), ("per_task_metrics.csv", task_metrics),
                             ("macro_metrics.csv", macros), ("matched_4_vs_8.csv", comparisons)):
        write_csv(output / filename, values)
    (output / "splits.json").write_text(json.dumps(splits, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for split, _ in balanced_splits():
        group = [r for r in state_metrics if r["split"] == split]
        fixed = [r for r in group if r["method"].startswith("fixed_")]
        plt.figure(figsize=(7, 5))
        plt.plot([r["mean_n"] for r in fixed], [r["under_rate"] for r in fixed], "o-", label="fixed N=1..10")
        for row in group:
            if row["method"].startswith("lookup_") or row["method"] in ("oracle", "calibration_median"):
                plt.scatter(row["mean_n"], row["under_rate"], label=row["method"])
        plt.xlabel("Average allocated Action-DiT NFE")
        plt.ylabel("Held-out under-allocation rate")
        plt.title(split + " — frozen task-held-out allocation")
        plt.legend(); plt.tight_layout(); plt.savefig(output / f"{split}_frontier.png", dpi=170); plt.close()
    return state_metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--minimum-accepted", type=int, default=MIN_ACCEPTED)
    args = p.parse_args()
    with args.states.open(newline="") as f:
        data = list(csv.DictReader(f))
    if len(data) != 550:
        raise ValueError("Primary dataset must contain all 550 delta=.01 states; no secondary mixing")
    run(data, args.output, args.minimum_accepted)
