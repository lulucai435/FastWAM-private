"""Compare complete matched RoboTwin logs collected with horizon_audit_enabled."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import yaml

ANSI = re.compile(r"\x1b\[[0-9;]*m")
SCORE = re.compile(r"Success rate: (\d+)/(\d+).*current seed: (\d+)")
PREFIX = "FASTWAM_HORIZON_EPISODE "


def read_episodes(root: Path, horizon: int):
    records = {}
    for path in sorted(root.rglob("eval_*.log")):
        pending = None
        previous_successes = 0
        for raw in path.read_text().splitlines():
            line = ANSI.sub("", raw)
            if line.startswith(PREFIX):
                if pending is not None:
                    raise ValueError(f"Missing seed/result before next episode in {path}")
                pending = json.loads(line[len(PREFIX):])
            match = SCORE.search(line)
            if match:
                if pending is None:
                    raise ValueError(f"Missing horizon audit record in {path}")
                successes, count, seed = map(int, match.groups())
                if (pending["episode_index"] != count - 1
                        or successes - previous_successes != int(pending["success"])):
                    raise ValueError(f"Simulator/audit result mismatch in {path}")
                previous_successes = successes
                if (pending["action_horizon"], pending["replan_steps"], pending["num_inference_steps"]) != (horizon, 24, 10):
                    raise ValueError(f"Requires H{horizon}/E24/N10 in {path}")
                if pending.get("sigma_shift") != 5.0:
                    raise ValueError(f"Requires explicit released sigma shift 5 in {path}")
                if pending["planning_calls"] != (pending["policy_steps"] + 23) // 24:
                    raise ValueError(f"Inconsistent planning calls in {path}")
                key = (pending["task_config"], pending["task"], seed)
                if key in records:
                    raise ValueError(f"Duplicate episode: {key}")
                records[key] = dict(pending, seed=seed, log=str(path))
                pending = None
        if pending is not None:
            raise ValueError(f"Incomplete final episode in {path}")
    if not records:
        raise ValueError(f"No completed audited episodes in {root}")
    return records


def compare(h32, h64, tasks, episodes_per_task):
    if h32.keys() != h64.keys():
        raise ValueError("H32/H64 accepted task/config/seed sets differ; cannot claim matched comparison")
    expected = {(phase, task) for phase in ("demo_clean", "demo_randomized") for task in tasks}
    counts = defaultdict(int)
    groups = defaultdict(list)
    matched_failures = []
    for key in sorted(h32):
        phase, task, seed = key
        a, b = h32[key], h64[key]
        if a["instruction"] != b["instruction"]:
            raise ValueError(f"Instruction mismatch: {key}")
        counts[(phase, task)] += 1
        for group in ("overall", phase, phase + "/" + task):
            groups[group].append((a, b))
        if not (a["success"] and b["success"]):
            matched_failures.append({"task_config": phase, "task": task, "seed": seed,
                                     "h32_success": a["success"], "h64_success": b["success"]})
    if set(counts) != expected or any(n != episodes_per_task for n in counts.values()):
        raise ValueError("Incomplete task/condition/episode coverage")
    summaries = {}
    for group, pairs in groups.items():
        n = len(pairs)
        summaries[group] = {
            "episodes": n,
            "h32_success_rate": sum(a["success"] for a, b in pairs) / n,
            "h64_success_rate": sum(b["success"] for a, b in pairs) / n,
            "h32_mean_planning_calls": sum(a["planning_calls"] for a, b in pairs) / n,
            "h64_mean_planning_calls": sum(b["planning_calls"] for a, b in pairs) / n,
            "h32_only_successes": sum(a["success"] and not b["success"] for a, b in pairs),
            "h64_only_successes": sum(b["success"] and not a["success"] for a, b in pairs),
            "both_failures": sum(not a["success"] and not b["success"] for a, b in pairs),
        }
    return {"conditions": {"E": 24, "N": 10, "sigma_shift": 5.0}, "summaries": summaries,
            "matched_failures": matched_failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h32", type=Path, required=True)
    parser.add_argument("--h64", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes-per-task", type=int, default=100)
    parser.add_argument("--tasks", nargs="+", help="Default: all current RoboTwin evaluation tasks")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    tasks = args.tasks or list(yaml.safe_load((root / "third_party/RoboTwin/task_config/_eval_step_limit.yml").read_text()))
    result = compare(read_episodes(args.h32, 32), read_episodes(args.h64, 64), tasks, args.episodes_per_task)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["summaries"]["overall"], indent=2))


if __name__ == "__main__":
    main()
