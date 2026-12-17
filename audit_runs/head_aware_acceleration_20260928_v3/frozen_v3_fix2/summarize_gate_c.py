"""Summarize fixed-state numerical fidelity; no tuning or classification here."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from gate_c import all_states


def percentile(values):
    v = np.asarray(values, dtype=np.float64)
    return dict(n=int(v.size), median=float(np.median(v)), p90=float(np.percentile(v, 90)),
                p95=float(np.percentile(v, 95)), maximum=float(np.max(v)), mean=float(np.mean(v)))


def main(actions_dir: Path, output: Path):
    assert (actions_dir / "GATE_C_COMPLETE.json").exists()
    manifest = json.loads((actions_dir / "manifest.json").read_text())
    names = manifest["configurations"]
    assert len(names) == 15
    rows = []
    for state in all_states():
        with np.load(actions_dir / f"state{state['id']:04d}.npz", allow_pickle=False) as data:
            assert set(names) <= set(data.files)
            baseline = data["full_group"]
            assert baseline.shape == (32, 7)
            baseline_exec = data["exec__full_group"]
            for name in ["full_eager", "full_production", *names]:
                action = data[name]
                delta = action - baseline
                abs_delta = np.abs(delta)
                flat = int(np.argmax(abs_delta))
                pos, channel = np.unravel_index(flat, abs_delta.shape)
                execution = data["exec__" + name]
                changed = execution[:, -1] != baseline_exec[:, -1]
                rows.append(dict(state_id=state["id"], suite=state["key"][0], task=int(state["key"][1]),
                                 episode=int(state["key"][2]), phase=state["phase"], method=name,
                                 rmse_h32=float(np.sqrt(np.mean(delta**2))),
                                 rmse_first4=float(np.sqrt(np.mean(delta[:4]**2))),
                                 rmse_first_e=float(np.sqrt(np.mean(delta[:10]**2))),
                                 channel_rmse=np.sqrt(np.mean(delta**2, axis=0)).tolist(),
                                 max_abs=float(abs_delta[pos, channel]), max_position=int(pos),
                                 max_channel=int(channel), gripper_changed_h32=int(changed.sum()),
                                 gripper_changed_first_e=int(changed[:10].sum())))
    output.mkdir(parents=True, exist_ok=True)
    (output / "per_state.json").write_text(json.dumps(rows, indent=2) + "\n")
    summary = {}
    for cohort in ("discovery", "validation", "all"):
        cohort_rows = [r for r in rows if cohort == "all" or r["phase"] == cohort]
        summary[cohort] = {}
        for name in ["full_eager", "full_production", *names]:
            selected = [r for r in cohort_rows if r["method"] == name]
            summary[cohort][name] = dict(
                rmse_h32=percentile([r["rmse_h32"] for r in selected]),
                rmse_first4=percentile([r["rmse_first4"] for r in selected]),
                rmse_first_e=percentile([r["rmse_first_e"] for r in selected]),
                max_abs=max(selected, key=lambda r:r["max_abs"]),
                gripper_changed_states=sum(r["gripper_changed_h32"] > 0 for r in selected),
                gripper_changed_first_e_states=sum(r["gripper_changed_first_e"] > 0 for r in selected),
                gripper_changed_first_e_total=sum(r["gripper_changed_first_e"] for r in selected),
                per_task={f"{suite}:{task}": percentile([r["rmse_first_e"] for r in selected
                    if r["suite"] == suite and r["task"] == task])
                    for suite, task in sorted({(r["suite"], r["task"]) for r in selected})})
    by_state = {(r["state_id"], r["method"]): r for r in rows}
    paired = {}
    for cohort in ("discovery", "validation", "all"):
        ids = [s["id"] for s in all_states() if cohort == "all" or s["phase"] == cohort]
        paired[cohort] = {}
        for tau in (.001, .01, .05):
            prefix = f"tau_{tau:g}"
            aware = prefix + "_head_aware"
            controls = [prefix + f"_random_{seed}" for seed in (3407, 3408, 3409)] + [prefix + "_uniform_budget"]
            paired[cohort][prefix] = {}
            for control in controls:
                d = np.asarray([by_state[i, control]["rmse_first_e"] - by_state[i, aware]["rmse_first_e"] for i in ids])
                paired[cohort][prefix][control] = dict(first_e_control_minus_aware=percentile(d),
                    aware_better_states=int((d > 0).sum()), ties=int((d == 0).sum()),
                    control_better_states=int((d < 0).sum()))
    (output / "summary.json").write_text(json.dumps(dict(metrics=summary, paired=paired,
        baseline="all comparisons against all-head full-group SDPA; full_eager and full_production show numerical drift",
        replan_steps=10, action_horizon=32,
        interpretation="Frozen-state fidelity only; gripper uses saved project postprocessing; no closed-loop success claim"), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--actions-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.actions_dir, args.output)
