"""Count unique completed fixed68 scenes across reused and new episode receipts."""
from worker import ROOT, now, read, route_paths, write

def main():
    by_task = {}
    for task, scenes in read(ROOT/"COHORT.json")["tasks"].items():
        result = dict(scored=0,success=0,reused=0)
        for scene in scenes:
            episode, ref = route_paths("fixed68",task,scene["scene"])
            if ref.exists():
                assert not episode.exists()
                row = read(ref)
                result["reused"] += 1
            elif episode.exists():
                row = read(episode)
                assert row["arm"] == "fixed68" and row["total_layer_calls"] == row["replans"] * 68
            else:
                continue
            assert row["pair_sha256"] == scene["pair_sha256"] and type(row["success"]) is bool
            result["scored"] += 1
            result["success"] += row["success"]
        by_task[task] = result
    total = {k:sum(row[k] for row in by_task.values()) for k in ("scored","success","reused")}
    write(ROOT/"results.json",dict(updated=now(),target=500,**total,tasks=by_task))
    print(total,flush=True)

if __name__ == "__main__":
    main()
