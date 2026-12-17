"""Prepare the shared weighted97 arm from the published paired-SR protocol."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
JOINT = ROOT.parent / "acs50_joint_20261129_v1"
ARM = "weighted97"
sys.path.insert(0, str(JOINT / "bank"))
import build as baseline
from schedule_solver import mask_score, solve_schedule

SCHEDULER = ROOT.parent / "action_residual_acs_20261019_v1/source/src/fastwam/models/wan22/schedulers/scheduler_continuous.py"
PRIOR = ROOT.parent / "alternative_directions_20261031_v1/CPU_DIAGNOSTICS.json"


def freeze(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(f"Existing frozen file differs: {path}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as f:
        f.write(data)


def frozen_json(path, value):
    freeze(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def snapshot(src, dest, edits=()):
    contents = src.read_text()
    for before, after in edits:
        assert contents.count(before) == 1, (src, before)
        contents = contents.replace(before, after)
    freeze(dest, contents.encode())


def main():
    reference_path = JOINT / "bank/SCHEDULES.json"
    reference = baseline.read(reference_path)
    shared, table = baseline.checked_shared_table(baseline.read(baseline.CALIBRATION / "SCHEDULES.json"),
                                                 baseline.read(baseline.REFERENCE / "SCHEDULES.json"))
    assert baseline.sha(table) == reference["calibration"]["table_sha256"]
    assert baseline.sha(baseline.SOLVER) == reference["calibration"]["solver_sha256"]
    constraints = reference["constraints"]
    assert constraints["terminal_anchor"] and constraints["require_step_coverage"] and constraints["prefix_layers"] == 0
    old = reference["by_budget"]["97"]
    assert old["quota_mode"] == "free" and old["step_weights"] == [1.] * 10

    mod = importlib.util.spec_from_file_location("frozen_scheduler", SCHEDULER)
    scheduler = importlib.util.module_from_spec(mod)
    mod.loader.exec_module(scheduler)
    _, ds = scheduler.WanContinuousFlowMatchScheduler().build_inference_schedule(10, torch.device("cpu"),
                                                                                 torch.bfloat16, shift_override=5.)
    deltas = ds.double().numpy()
    assert np.array_equal(deltas, baseline.read(PRIOR)["schedules"]["5.0"]["torch.bfloat16"]["deltas"])
    weights = np.abs(deltas)
    result = solve_schedule(shared, total_calls=97, step_weights=weights, **constraints)
    result.update(calls=97, mask_sha256=baseline.mask_digest(result["mask"]))
    mask, oldmask = (np.asarray(r["mask"]) for r in (result, old))
    assert mask.shape == (10, 30) and mask.dtype == np.bool_ and (~mask).sum() == 97
    assert not mask[[0, 9]].any() and not mask.all(axis=1).any()
    assert result["mip_gap"] == 0 and result["optimal_within_solver_tolerances"]
    old_weighted = mask_score(shared, oldmask, weights)
    assert result["weighted_score"] >= old_weighted - 1e-8
    assert abs(result["weighted_score"] - mask_score(shared, mask, weights)) < 1e-8
    comparison = dict(original_mask=old["mask_sha256"], original_per_step=old["calls_per_step"],
                      changed_positions=int(np.count_nonzero(oldmask != mask)),
                      moves=int(np.count_nonzero(oldmask & ~mask)), original_plain_score=old["unweighted_score"],
                      original_weighted_score=old_weighted, scheduler=str(SCHEDULER),
                      scheduler_sha256=baseline.sha(SCHEDULER), deltas=deltas.tolist())
    bank = dict(constraints=constraints, by_budget={"97": result}, calibration=reference["calibration"],
                original_bank_sha256=baseline.sha(reference_path), comparison=comparison)
    frozen_json(ROOT / "bank/SCHEDULES.json", bank)
    freeze(ROOT / "COHORT.json", (JOINT / "COHORT.json").read_bytes())
    for src in sorted((JOINT / "routes").glob("*")):
        if src.suffix not in (".sh", ".py"):
            continue
        edits = []
        if src.name == "common.py":
            edits = [
                ("'shared97': (97,), 'task97': (97,)", "'shared97': (97,), 'task97': (97,), 'weighted97': (97,)"),
                ("assert shared['by_budget']['97']['mask'] == old['shared50']['mask']",
                 "assert arm == 'weighted97' and shared['comparison']['original_mask'] == old['shared50']['mask_sha256']\n"
                 "    assert shared['by_budget']['97']['step_weights'] != [1.] * 10"),
                ("if arm in ('shared97', 'task97'):", "if arm in ('shared97', 'task97', 'weighted97'):")]
        if src.name == "run_task.sh":
            edits = [("^(shared97|task97|stage_budget|first165|fixed165)$", "^weighted97$")]
        snapshot(src, ROOT / "routes" / src.name, edits)
    snapshot(JOINT / "worker.py", ROOT / "worker.py", [
        ('("full300", "bac75", "shared97", "task97", "stage_budget", "first165", "fixed165")', '("weighted97",)')])
    sys.path.insert(0, str(ROOT / "routes"))
    import common
    os.environ["SR_ARM"] = ARM
    cohort = baseline.read(ROOT / "COHORT.json")["tasks"]
    assert len(cohort) == 50 and len({row["pair_sha256"] for rows in cohort.values() for row in rows}) == 500
    for task, rows in cohort.items():
        assert common.bank(task, ARM)[97]["mask_sha256"] == result["mask_sha256"]
        assert len(rows) == 10
        for i, row in enumerate(rows):
            assert row["scene"] == i and baseline.sha(common.pair_path(task, i)) == row["pair_sha256"]
    print(result["mask_sha256"], result["calls_per_step"], comparison["moves"], "moves, 500 frozen scenes", flush=True)


if __name__ == "__main__":
    main()
