"""Verify the 500 canonical scenes and import the 40 previously scored fixed68 rollouts."""
import json
import os
from pathlib import Path
import sys
from worker import ROOT, read, sha, write, validate_scenes

sys.path.insert(0, str(ROOT/"routes"))
from common import bank, cases, check_decision, existing_pair, load_episode

def main():
    arm = "fixed68"
    os.environ["SR_ARM"] = arm
    cohort = read(ROOT/"COHORT.json")
    source = ROOT.parent/"primitive_low68_shared50_20261201_v1"
    assert sha(ROOT/"COHORT.json") == sha(ROOT.parent/"acs50_joint_20261129_v1/COHORT.json")
    assert sha(ROOT/"bank/SCHEDULES.json") == sha(source/"bank/SCHEDULES.json")
    old = {(r["task"], r["scene"]): r for r in read(source/"controls.json")}
    assert len(old) == 40 and len(cohort["tasks"]) == 50
    queued = []
    reused = []
    success = 0
    for task, rows in cohort["tasks"].items():
        validate_scenes(cohort, task)
        assert len(rows) == len(cases(task)) == 10
        digest = bank(task, arm)[68]["mask_sha256"]
        for row in rows:
            scene = row["scene"]
            pair = existing_pair(task,scene)
            assert row["seed"] == pair["scene_seed"]
            check_decision(arm,scene,dict(arm=arm,plan_index=scene,budget=68),0)
            if (task,scene) not in old:
                queued.append(dict(task=task,**row))
                continue
            p = source/"runs"/task/f"{scene:02d}_fixed68.json"
            r = read(p)
            assert r["task"] == task and r["scene"] == scene and r["arm"] == arm
            assert r["pair_sha256"] == row["pair_sha256"] == old[task,scene]["pair_sha256"]
            assert r["seed"] == row["seed"] and type(r["success"]) is bool
            assert r["study_sha256"] == sha(source/"manifest.sha256")
            assert sha(Path(r["video"])) == r["video_sha256"] and sha(Path(r["trace"])) == r["trace_sha256"]
            with open(r["trace"]) as stream:
                plans = [json.loads(line) for line in stream]
            assert 0 < len(plans) == r["replans"] and all(p["budget"] == p["layer_calls"] == 68
                   and p["planning_index"] == i and p["mask_sha256"] == digest for i,p in enumerate(plans))
            receipt = dict(source=str(p),source_sha256=sha(p),mask_sha256=digest,success=r["success"],**row)
            write(ROOT/"reuse"/arm/task/f"{scene:04d}.json",receipt)
            assert load_episode(task,scene)["success"] == r["success"]
            reused.append((task,scene))
            success += r["success"]
    assert set(reused)==set(old) and len(queued)==460 and len({r["pair_sha256"] for r in queued})==460
    write(ROOT/"coverage.json",dict(target=500,reused=len(reused),reused_success=success,new_rollouts=queued))
    print("Verified",len(reused),"reused,",len(queued),"new,",success,"previous successes")
if __name__ == "__main__":
    main()
