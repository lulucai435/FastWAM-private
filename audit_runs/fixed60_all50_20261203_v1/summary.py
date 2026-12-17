"""Aggregate completed fixed60 rollouts and their matched fixed68 outcomes."""
from pathlib import Path
from worker import ROOT, now, read, write


def main():
    control_file = ROOT.parent / "fixed68_all50_20261202_v1/paired_latency_final500.json"
    controls = read(control_file)
    control_index = controls["record_order"].index("fixed68")
    tasks = {}
    for case in controls["cases"]:
        task, index = case["task"], case["scene"]
        row = tasks.setdefault(task, dict(scored=0, success=0, fixed68_success=0, gained=0, lost=0,
                                          plans=0, selection_and_model_ms=0.0))
        path = ROOT / "runs/fixed60" / task / "episodes" / f"{index:04d}.json"
        if not path.exists():
            continue
        episode = read(path)
        baseline = read(Path(case["records"][control_index]))
        assert episode["pair_sha256"] == case["pair_sha256"] == baseline["pair_sha256"]
        assert episode["arm"] == "fixed60" and baseline["arm"] == "fixed68"
        assert episode["total_layer_calls"] == episode["replans"] * 60
        current, old = episode["success"], baseline["success"]
        assert type(current) is bool and type(old) is bool
        row["scored"] += 1
        row["success"] += current
        row["fixed68_success"] += old
        row["gained"] += current and not old
        row["lost"] += old and not current
        row["plans"] += episode["replans"]
        row["selection_and_model_ms"] += episode["total_selection_and_model_ms"]
    total = {k: sum(row[k] for row in tasks.values()) for k in next(iter(tasks.values()))}
    total["ms_per_plan"] = total["selection_and_model_ms"] / total["plans"] if total["plans"] else None
    write(ROOT / "results.json", dict(updated=now(), target=500, **total, tasks=tasks))
    print(total, flush=True)


if __name__ == "__main__":
    main()
