"""Report held-out allocation results without merging repeated fold states."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def report(root):
    rows = read(root / "heldout_metrics.csv")
    primary = [r for r in rows if r["method"] == "lookup_90"]
    if len(primary) != 6:
        raise ValueError("Expected six separately reported balanced folds")
    tasks = read(root / "per_task_metrics.csv")
    lines = ["# Training-free token_dispersion_l29 proper-N calibration audit", "",
             "Primary delta=.01. Primary calibration coverage=90%; 80/95% are sensitivity only.",
             "All results are offline allocations on oracle-visited states, not closed-loop success.", "",
             "## 90% coverage: held-out results", "",
             "| Split | States | Mean N | NFE reduction | Under | Over | Exact | Under mean/median/max deficit | Deficit ≥2/≥3 among under |",
             "|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for r in primary:
        deficit = "/".join(r[k] for k in ("under_mean_deficit", "under_median_deficit", "under_max_deficit"))
        severity = "/".join(r[k] for k in ("under_fraction_deficit_ge2", "under_fraction_deficit_ge3"))
        lines.append(f"| {r['split']} | {r['states']} | {float(r['mean_n']):.3f} | {float(r['theoretical_nfe_reduction']):.2%} | "
                     f"{float(r['under_rate']):.2%} | {float(r['over_rate']):.2%} | {float(r['exact_rate']):.2%} | {deficit} | {severity} |")
    lines += ["", "Each fold is reported independently. Repeated held-out states are never pooled into an enlarged sample.",
              "Per-N calibration prefix coverage is not a guarantee of overall mapping coverage.", "",
              "## Fixed-N allocation frontier", ""]
    for r in primary:
        fixed = [x for x in rows if x["split"] == r["split"] and x["method"].startswith("fixed_")]
        mean, under = float(r["mean_n"]), float(r["under_rate"])
        dominated = [x["method"] for x in fixed if mean <= float(x["mean_n"]) and under <= float(x["under_rate"])
                     and (mean < float(x["mean_n"]) or under < float(x["under_rate"]))]
        dominators = [x["method"] for x in fixed if float(x["mean_n"]) <= mean and float(x["under_rate"]) <= under
                      and (float(x["mean_n"]) < mean or float(x["under_rate"]) < under)]
        lines.append(f"- {r['split']}: lookup90 dominates {', '.join(dominated) or 'no fixed-N point'}; "
                     f"is dominated by {', '.join(dominators) or 'no fixed-N point'}.")
    lines += ["", "Pointwise dominance is descriptive on these held-out states; it does not establish a universal allocation frontier.",
              "All fixed N=1..10, calibration-only median N, oracle mean N*, and lookup80/90/95 are in `heldout_metrics.csv` and fold frontier plots.",
              "", "## Per-task stability", "",
              "| Split | Task | Mean N | Oracle mean N* | Under rate | Zero-inclusive average deficit |",
              "|---|---|---:|---:|---:|---:|"]
    for r in tasks:
        if r["method"] == "lookup_90":
            lines.append(f"| {r['split']} | {r['suite']}/task{r['task_id']} | {float(r['mean_n']):.3f} | "
                         f"{float(r['oracle_mean_n']):.3f} | {float(r['under_rate']):.2%} | {float(r['mean_deficit_all_states']):.3f} |")
    lines += ["", "Task-macro and suite-macro results are in `macro_metrics.csv`.", "",
              "## Does 8-task calibration improve over 4?", "",
              "Use `matched_4_vs_8.csv`: each comparison evaluates both tables on exactly the same four held-out tasks/state IDs.",
              "The two possible 4-task tables for each held task ID are reported separately, not pooled.", "",
              "| Held task ID | 4-cal task ID | Mean N (4/8 cal) | Under rate (4/8 cal) |",
              "|---:|---:|---|---|"]
    comparisons = read(root / "matched_4_vs_8.csv")
    pairs = {}
    for r in comparisons:
        if float(r["coverage"]) == .9:
            pairs.setdefault((r["held_task_id"], r["four_cal_task_id"]), {})[int(r["calibration_tasks"])] = r
    for (held, cal), pair in sorted(pairs.items()):
        a, b = pair[4], pair[8]
        lines.append(f"| {held} | {cal} | {float(a['mean_n']):.3f}/{float(b['mean_n']):.3f} | "
                     f"{float(a['under_rate']):.2%}/{float(b['under_rate']):.2%} |")
    lines += ["", "## Historical ridge reference", "",
              "The previous first-hidden-feature ridge audit is a secondary historical reference only. No new ridge is trained or tuned.",
              "Unless matched predictions on the current primary states exist, ridge must not be overlaid as if it shared these folds.",
              "", "## Interpretation gate", "",
              "Use all three 4-task folds, worst held-out tasks, deficits and matched 4-vs-8 results to decide whether few-task calibration generalizes.",
              "A numerical table alone does not authorize implementation or execution of a closed-loop rule. The final interpretation must explicitly answer whether a true closed-loop follow-up is justified.",
              "No offline allocation result establishes success-rate preservation."]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis", type=Path, required=True)
    args = p.parse_args()
    report(args.analysis)
