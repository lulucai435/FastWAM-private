"""Summarize matched success, upgrade frequency and measured plan latency."""
import json
from pathlib import Path
from primitive import ARMS, ROOT, TASKS

def read(path):
    return json.loads(path.read_text())

def verify_pair(fixed, dynamic):
    assert fixed["pair_sha256"] == dynamic["pair_sha256"] and fixed["base_sha256"] == dynamic["base_sha256"]
    assert fixed["plans97"] == [] and len(dynamic["plans97"]) <= 3
    for r in (fixed, dynamic):
        assert r["total_layer_calls"] == 70*r["replans"] + 27*len(r["plans97"])
    fixed_trace = Path(fixed["trace"])
    dynamic_trace = Path(dynamic["trace"])
    with fixed_trace.open() as a, dynamic_trace.open() as b:
        for left, right in zip(a, b):
            x, y = json.loads(left), json.loads(right)
            assert x["input_sha256"] == y["input_sha256"]
            if x["mask_sha256"] == y["mask_sha256"]:
                assert x["action_sha256"] == y["action_sha256"]
            if x["executed_prefix_action_sha256"] != y["executed_prefix_action_sha256"]:
                assert y["budget"] == 97
                break
        else:
            assert (fixed["success"],fixed["steps"],fixed["replans"]) == (
                dynamic["success"],dynamic["steps"],dynamic["replans"])

def metrics(pairs):
    n = len(pairs)
    fixed = [a for a,b,full in pairs]
    result = dict(paired=n, full300=sum(full for a,b,full in pairs),
                  fixed97=sum(a["baseline_success"] for a in fixed))
    if n:
        result["fixed97_model_selector_ms_per_plan"] = (sum(r["baseline_selection_and_model_ms"] for r in fixed) /
                                                      sum(r["baseline_replans"] for r in fixed))
    for i,arm in enumerate(ARMS):
        rows = [pair[i] for pair in pairs]
        plans = sum(r["replans"] for r in rows)
        result[arm] = dict(success=sum(r["success"] for r in rows),
                           gained_vs_97=sum(r["success"] and not r["baseline_success"] for r in rows),
                           lost_vs_97=sum(r["baseline_success"] and not r["success"] for r in rows),
                           upgraded_plans=sum(len(r["plans97"]) for r in rows),plans=plans,
                           total_layer_calls=sum(r["total_layer_calls"] for r in rows))
        if n:
            result[arm]["model_selector_ms_per_plan"] = sum(r["selection_and_model_ms"] for r in rows)/plans
            result[arm]["mean_rollout_wall_s"] = sum(r["wall_s"] for r in rows)/n
    result["progress_gained_vs_70"] = sum(b["success"] and not a["success"] for a,b,full in pairs)
    result["progress_lost_vs_70"] = sum(a["success"] and not b["success"] for a,b,full in pairs)
    return result

def summary():
    all_pairs = []
    tasks = {}
    for task in TASKS:
        pairs = []
        for scene in range(10):
            paths = [ROOT/"runs"/task/f"{scene:02d}_{arm}.json" for arm in ARMS]
            if not all(path.exists() for path in paths):
                continue
            a,b = map(read,paths)
            verify_pair(a,b)
            full = read(ROOT.parent/"bac50_10scenes_20261126_v1/runs"/task/"search/episodes"/f"{2*scene:04d}.json")
            assert full["case"]["arm"] == "full300" and full["pair_sha256"] == a["pair_sha256"]
            pairs.append((a,b,full["success"]))
        tasks[task] = metrics(pairs)
        all_pairs.extend(pairs)
    return dict(total=metrics(all_pairs),tasks=tasks)

if __name__ == "__main__":
    print(json.dumps(summary(),indent=2))
