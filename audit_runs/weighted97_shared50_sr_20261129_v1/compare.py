"""Read published paired episodes and summarize SR and observed planning times."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
JOINT = ROOT.parent / "acs50_joint_20261129_v1"
BASE = ROOT.parent / "bac50_10scenes_20261126_v1"
sys.path.insert(0, str(ROOT / "routes"))
import common


def read(path):
    return json.loads(path.read_text())


def reference_episode(task, scene, arm):
    if arm == "full300":
        path = BASE / "runs" / task / "search/episodes" / f"{2*scene:04d}.json"
        return read(path) if path.is_file() else None
    pointer = JOINT / "reuse/shared97" / task / f"{scene:04d}.json"
    if pointer.is_file():
        row = read(pointer)
        source = Path(row["source"]).read_bytes()
        assert row["source_sha256"] == hashlib.sha256(source).hexdigest()
        episode = json.loads(source)
        assert row["success"] == episode["success"]
        return episode
    path = JOINT / "runs/shared97" / task / "episodes" / f"{scene:04d}.json"
    return read(path) if path.is_file() else None


def summarize(pairs):
    n = len(pairs)
    if not n:
        return dict(scenes=0)
    wins = [sum(pair[i]["success"] for pair in pairs) for i in range(2)]
    per_plan_ms = [sum(pair[i]["total_selection_and_model_ms"] for pair in pairs)
                   / sum(pair[i]["replans"] for pair in pairs) for i in range(2)]
    return dict(scenes=n, tasks=len({p[0]["task"] for p in pairs}),
                weighted_success=wins[0], comparator_success=wins[1],
                weighted_only=sum(a["success"] and not b["success"] for a, b in pairs),
                comparator_only=sum(b["success"] and not a["success"] for a, b in pairs),
                weighted_selector_model_ms_per_plan=per_plan_ms[0], comparator_selector_model_ms_per_plan=per_plan_ms[1])


def main():
    os.environ["SR_ARM"] = "weighted97"
    pairs = {arm: [] for arm in ("shared97", "full300")}
    cohort = read(ROOT / "COHORT.json")["tasks"]
    old_sha = read(ROOT / "bank/SCHEDULES.json")["comparison"]["original_mask"]
    finished = []
    for path in sorted((ROOT / "runs/weighted97").glob("*/episodes/*.json")):
        task, scene = path.parent.parent.name, int(path.stem)
        record = common.load_episode(task, scene)
        assert record["pair_sha256"] == cohort[task][scene]["pair_sha256"]
        finished.append(record["success"])
        for arm, rows in pairs.items():
            other = reference_episode(task, scene, arm)
            if other is None:
                continue
            assert record["pair_sha256"] == other["pair_sha256"]
            assert record["scene_seed"] == other["scene_seed"]
            if "initial_observation_sha256" in other:
                assert record["initial_observation_sha256"] == other["initial_observation_sha256"]
            assert record["plans"][0]["input_sha256"] == other["plans"][0]["input_sha256"]
            if arm == "shared97":
                assert other["case"]["arm"] in ("shared97", "shared50")
                assert all(p["mask_sha256"] == old_sha and p["layer_calls"] == 97 for p in other["plans"])
            else:
                assert other["case"]["arm"] == "full300"
            rows.append((record, other))
    result = dict(target=500, completed=len(finished), successful=sum(finished),
                  comparisons={arm: summarize(rows) for arm, rows in pairs.items()})
    common.write(ROOT / "results/STATUS.json", result)
    print(json.dumps(result, indent=2))
    return result


def watch():
    # Revalidate the first episode, then each batch of ten, then the final pairs.
    # The full300 comparator is still filling in its own 500-scene cohort.
    last = None
    while True:
        n = sum(1 for _ in (ROOT / "runs/weighted97").glob("*/episodes/*.json"))
        full = sum(1 for p in (BASE / "runs").glob("*/search/episodes/*.json") if int(p.stem) % 2 == 0) if n == 500 else 0
        progress = (n > 0, n // 10, full // 10)
        if progress != last:
            result = main()
            if result["completed"] == result["comparisons"]["full300"]["scenes"] == 500:
                return
            last = progress
        time.sleep(60)


if __name__ == "__main__":
    if sys.argv[1:] == ["--watch"]:
        watch()
    elif len(sys.argv) == 1:
        main()
    else:
        raise SystemExit("Usage: compare.py [--watch]")
