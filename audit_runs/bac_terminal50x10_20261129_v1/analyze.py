"""Pair each published native outcome on the exact same scene and first model input."""
from functools import lru_cache
from pathlib import Path
import fcntl

from common import ROOT, bank, load_episode, protocol, read, sha, write
from receipt import reused

BASE = ROOT.parent / "bac50_10scenes_20261126_v1"
JOINT = ROOT.parent / "acs50_joint_20261129_v1"
WEIGHTED = ROOT.parent / "weighted97_shared50_sr_20261129_v1"


@lru_cache(None)
def masks():
    sched = read(WEIGHTED / "bank/SCHEDULES.json")
    return {"shared97": sched["comparison"]["original_mask"],
            "weighted97": sched["by_budget"]["97"]["mask_sha256"]}


def reference(task, scene, arm):
    if arm in ("bac75", "full300"):
        idx = 2 * scene + int(arm == "bac75")
        path = BASE / "runs" / task / "search/episodes" / f"{idx:04d}.json"
    elif arm == "weighted97":
        path = WEIGHTED / "runs/weighted97" / task / "episodes" / f"{scene:04d}.json"
    else:
        pointer = JOINT / "reuse/shared97" / task / f"{scene:04d}.json"
        if pointer.is_file():
            origin = read(pointer)
            path = Path(origin["source"])
            assert sha(path) == origin["source_sha256"]
        else:
            path = JOINT / "runs/shared97" / task / "episodes" / f"{scene:04d}.json"
    if not path.exists():
        return None
    r = read(path)
    assert r["case"]["arm"] in ((arm, "shared50") if arm == "shared97" else (arm,))
    assert (r["task"], r["canonical_scene_id"]) == (task, scene)
    assert type(r["success"]) is bool and len(r["plans"]) == r["replans"] > 0
    if arm in masks():
        assert all(p["mask_sha256"] == masks()[arm] and p["layer_calls"] == 97 for p in r["plans"])
    elif arm == "bac75":
        parent = bank()["by_task"][task]["author_terminal"]["workload"]["parent_post_bua_mask_sha256"]
        assert all(p["mask_sha256"] == parent for p in r["plans"])
    else:
        assert all(p["arm"] == "full300" and p["refreshed_submodules"] == 900 for p in r["plans"])
    return r


def report():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with (out / "analysis.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cohort = read(ROOT / "COHORT.json")["tasks"]
        rows = []
        pairs = {arm: [] for arm in ("bac75", "full300", "shared97", "weighted97")}
        for task in protocol()["tasks"]:
            for scene, ref in enumerate(cohort[task]):
                current = load_episode(task, scene, artifacts=False)
                if current is None:
                    continue
                assert current["pair_sha256"] == ref["pair_sha256"] and current["scene_seed"] == ref["seed"]
                outcomes = {"author_terminal": current["success"]}
                for arm, paired in pairs.items():
                    other = reference(task, scene, arm)
                    if other is None:
                        continue
                    assert current["pair_sha256"] == other["pair_sha256"] and current["scene_seed"] == other["scene_seed"]
                    assert current["plans"][0]["input_sha256"] == other["plans"][0]["input_sha256"]
                    if "initial_observation_sha256" in other:
                        assert current["initial_observation_sha256"] == other["initial_observation_sha256"]
                    outcomes[arm] = other["success"]
                    paired.append((current["success"], other["success"],
                                   current["total_selection_and_model_ms"], current["replans"],
                                   other["total_selection_and_model_ms"], other["replans"]))
                rows.append(dict(task=task, scene=scene, pair_sha256=ref["pair_sha256"],
                                 pilot_reuse=f"{task}/{scene}" in reused(), outcomes=outcomes))
        summaries = {}
        for arm, paired in pairs.items():
            n = len(paired)
            yes = sum(r[0] for r in paired)
            other = sum(r[1] for r in paired)
            summaries[arm] = dict(paired=n, corrected_success=yes, reference_success=other,
                                  corrected_SR=yes/n if n else None, reference_SR=other/n if n else None,
                                  corrected_only=sum(r[0] and not r[1] for r in paired),
                                  reference_only=sum(r[1] and not r[0] for r in paired),
                                  corrected_plan_ms=sum(r[2] for r in paired)/sum(r[3] for r in paired) if n else None,
                                  reference_plan_ms=sum(r[4] for r in paired)/sum(r[5] for r in paired) if n else None)
        success = sum(r["outcomes"]["author_terminal"] for r in rows)
        state = dict(target=500, completed=len(rows), success=success, SR=success/len(rows) if rows else None,
                     pilot_reuse=sum(r["pilot_reuse"] for r in rows), comparisons=summaries)
        write(out / "PAIRED_ROWS.json", rows)
        write(out / "STATUS.json", state)
        return state


if __name__ == "__main__":
    print(report())
