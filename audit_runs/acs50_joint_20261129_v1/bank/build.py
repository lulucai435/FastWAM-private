"""Freeze shared masks for the seven-arm comparison using only calibration data."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent.parent
CALIBRATION = AUDITS / "task_terminal97_all50_20261125_v1"
REFERENCE = AUDITS / "acs50_noprefix_10scenes_20261126_v1"
SOLVER = AUDITS / "acs_allocation_20261101_v1" / "schedule_solver.py"
sys.path.insert(0, str(SOLVER.parent))
from schedule_solver import mask_score, solve_schedule

BUDGETS = (70, 97, 150, 165)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mask_digest(mask):
    return hashlib.sha256(json.dumps(mask, separators=(",", ":")).encode()).hexdigest()


def checked_shared_table(cal, frozen):
    complete = read(CALIBRATION / "CALIBRATION_COMPLETE.json")
    assert complete["schedules_sha256"] == sha(CALIBRATION / "SCHEDULES.json")
    assert complete["task_tables"] == 50 and complete["episodes"] == 400 and complete["states"] == 1200
    entry = cal["shared50"]
    source = CALIBRATION / entry["table"]
    receipt = read(source.with_suffix(".json"))
    assert sha(source) == entry["table_sha256"] == receipt["table_sha256"] == frozen["shared50"]["table_sha256"]
    assert sha(source.with_suffix(".json")) == entry["table_receipt_sha256"] == frozen["shared50"]["table_receipt_sha256"]
    assert set(receipt["tasks"]) == set(cal["by_task"]) and len(receipt["tasks"]) == 50
    per_task = []
    for task in receipt["tasks"]:
        task_entry = cal["by_task"][task]
        path = CALIBRATION / task_entry["table"]
        task_receipt = read(path.with_suffix(".json"))
        assert sha(path.with_suffix(".json")) == task_entry["table_receipt_sha256"]
        assert sha(path) == task_entry["table_sha256"] == task_receipt["table_sha256"] == receipt["task_tables_sha256"][task]
        assert task_receipt["task"] == task and len(set(task_receipt["episodes"])) == 8 and task_receipt["state_count"] == 24
        per_task.append(np.load(path, allow_pickle=False))
    shared = np.load(source, allow_pickle=False)
    assert shared.shape == (30, 10, 10) and np.array_equal(shared, np.mean(per_task, axis=0))
    return shared, source


def main():
    cal = read(CALIBRATION / "SCHEDULES.json")
    frozen_path = REFERENCE / "SCHEDULES.json"
    assert sha(frozen_path) == read(REFERENCE / "MANIFEST.json")["files"]["SCHEDULES.json"]
    frozen = read(frozen_path)
    assert cal["cohort_sha256"] == sha(CALIBRATION / "COHORT.json")
    assert cal["protocol_sha256"] == sha(CALIBRATION / "CALIBRATION_PROTOCOL.json")
    assert sha(SOLVER) == frozen["calibration"]["solver_sha256"]
    shared, source = checked_shared_table(cal, frozen)
    constraints = dict(frozen["constraints"])
    assert constraints.pop("total_calls") == 97
    assert constraints["prefix_layers"] == 0 and constraints["require_step_coverage"] and constraints["terminal_anchor"]
    bank = {}
    for budget in BUDGETS:
        result = solve_schedule(shared, total_calls=budget, **constraints)
        mask = np.asarray(result["mask"])
        assert mask.dtype == np.bool_ and mask.shape == (10, 30)
        calls = (~mask).sum(axis=1)
        assert calls[0] == calls[-1] == 30 and calls.min() >= 1 and calls.sum() == budget
        assert calls.tolist() == result["calls_per_step"]
        assert result["optimal_within_solver_tolerances"] and result["mip_gap"] == 0
        assert abs(mask_score(shared, mask) - result["unweighted_score"]) < 1e-8
        result.update(calls=budget, mask_sha256=mask_digest(result["mask"]))
        if budget == 97:
            assert result["mask"] == frozen["shared50"]["mask"]
            assert result["mask_sha256"] == frozen["shared50"]["mask_sha256"]
        bank[str(budget)] = result
        print(budget, result["calls_per_step"], result["mask_sha256"], flush=True)
    output = dict(constraints=constraints, by_budget=bank, calibration=dict(
        tasks=50, episodes_per_task=8, states_per_episode=3, episodes=400, states=1200,
        table=os.path.relpath(source, ROOT), table_sha256=sha(source),
        table_receipt_sha256=sha(source.with_suffix(".json")),
        cohort_sha256=cal["cohort_sha256"], calibration_protocol_sha256=cal["protocol_sha256"],
        calibration_complete_sha256=sha(CALIBRATION / "CALIBRATION_COMPLETE.json"),
        source_schedules_sha256=sha(CALIBRATION / "SCHEDULES.json"), solver_sha256=sha(SOLVER),
        shared97_reference=os.path.relpath(frozen_path, ROOT), shared97_reference_sha256=sha(frozen_path)),
        mask_encoding="mask[denoising_step][action_block]; true reuses the cached residual")
    destination = ROOT / "SCHEDULES.json"
    if destination.exists():
        if read(destination) != output:
            raise RuntimeError(f"Recomputed bank differs from {destination}")
    else:
        with tempfile.NamedTemporaryFile(mode="w", dir=ROOT, delete=False) as stream:
            json.dump(output, stream, indent=2, allow_nan=False)
            stream.write("\n")
        path = Path(stream.name)
        path.chmod(0o644)
        path.replace(destination)
    print(destination, sha(destination))


if __name__ == "__main__":
    main()
