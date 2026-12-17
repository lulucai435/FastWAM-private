"""Freeze skill-to-mask lookup and evaluate both placements on the 500 canonical scenes."""
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from schedule_bank import schedules, TABLE
from skill_labels import SKILLS


ROOT = Path(__file__).resolve().parent
AUDIT = ROOT.parent
REFERENCE = AUDIT / "gripper_dynamic500_20261204_v1/BASELINES.json"
ROUTES = ROOT / "routes"


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    path = ROOT / "POLICY.json"
    mapping = read(path)["by_skill"]
    assert set(mapping) == set(SKILLS) and mapping["unknown"] == 68
    assert set(mapping.values()) <= {60, 68, 97, 150}
    rows = schedules()
    keys = ("mask", "mask_sha256", "total_calls", "prefix_layers", "calls_per_step")
    tables = {str(b): {k: rows[b][k] for k in keys} for b in sorted(set(mapping.values()))}
    execution = dict(by_skill=mapping, by_budget=tables, constraints=dict(prefix_layers=0),
                     shared_similarity_sha256=digest(TABLE), labeler_sha256=digest(ROOT/"skill_labels.py"),
                     policy_sha256=digest(path))
    output = ROOT / "EXECUTION_TABLES.json"
    if output.exists():
        assert read(output) == execution
    else:
        write(output, execution)
    return mapping


def progress(baselines):
    totals = {arm:Counter() for arm in ("skill", "random")}
    for arm, total in totals.items():
        for task, rows in baselines.items():
            for ref in rows:
                path = ROOT / "runs" / arm / task / "episodes" / f"{ref['scene']:04d}.json"
                if not path.is_file():
                    continue
                ep = read(path)
                assert ep["pair_sha256"] == ref["pair_sha256"] and ep["arm"] == arm
                total.update(dict(scored=1, success=ep["success"], fixed68_success=ref["success"],
                                  gains=ep["success"] and not ref["success"], losses=ref["success"] and not ep["success"],
                                  plans=ep["replans"], layer_calls=ep["total_layer_calls"],
                                  model_selector_ms=ep["total_selection_and_model_ms"], wall_s=ep["rollout_wall_s"]))
                if arm == "random":
                    paired = read(Path(ep["random_reference"]["path"]))
                    total["wins_vs_skill"] += ep["success"] and not paired["success"]
                    total["losses_vs_skill"] += paired["success"] and not ep["success"]
                    total["excess_over_68_calls_vs_skill"] += (ep["total_layer_calls"] - 68*ep["replans"]
                            - paired["total_layer_calls"] + 68*paired["replans"])
    write(ROOT / "CLOSED_LOOP.json", totals)
    return totals


def main():
    mapping = freeze()
    baselines = read(REFERENCE)
    assert len(baselines) == 50 and all(len(r) == 10 for r in baselines.values())
    if set(mapping.values()) == {68}:
        # Both placements select the exact baseline mask for every possible observation.
        write(ROOT / "CLOSED_LOOP.json", dict(equivalent_to_fixed68=True, paired=500,
              baseline_success=sum(r["success"] for rows in baselines.values() for r in rows),
              new_rollouts=0, reference=str(REFERENCE)))
        return
    attempt = str(time.time_ns())
    logs = ROOT / "closed_loop_attempts" / attempt
    logs.mkdir(parents=True)
    env = dict(os.environ, SR_SHARD="skill_budget_v1", ROLLOUT_ATTEMPT=attempt,
               PYTHONPATH=os.pathsep.join([str(ROOT), str(ROUTES), os.environ.get("PYTHONPATH","")]))
    pending = [(task,arm) for task in baselines for arm in ("skill","random")]
    errors = []
    for visit in range(2):
        retry = []
        for task,arm in pending:
            if arm == "random" and (task,"skill") in retry:
                retry.append((task,arm))
                continue
            with (logs / f"{task}_{arm}_{visit}.log").open("w") as log:
                result = subprocess.run([sys.executable, "-B", str(ROUTES/"runner.py")],
                    env=dict(env, SR_TASK=task, SR_ARM=arm), stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                retry.append((task,arm))
                errors.append([task,arm,visit,result.returncode])
            else:
                progress(baselines)
        pending = retry
        if not pending:
            break
    totals = progress(baselines)
    if pending or any(r["scored"] != 500 for r in totals.values()):
        raise RuntimeError(f"Incomplete pairs: {pending}; logs {logs}; errors {errors}")


if __name__ == "__main__":
    with (ROOT / "closed_loop.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
