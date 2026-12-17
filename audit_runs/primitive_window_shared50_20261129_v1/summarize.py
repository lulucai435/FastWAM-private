"""Compute paired totals only on scenes with both completed arms."""
from pathlib import Path
import json
from primitive import ROOT,TASKS,ARMS

def summary():
    result = []
    for task in TASKS:
        rows = []
        for scene in range(10):
            paths = [ROOT/"runs"/task/f"{scene:02d}_{arm}.json" for arm in ARMS]
            if not all(path.exists() for path in paths):
                continue
            a,b = [json.loads(path.read_text()) for path in paths]
            assert a["base_sha256"] == b["base_sha256"] and a["pair_sha256"] == b["pair_sha256"]
            rows.append((a,b))
        for i,arm in enumerate(ARMS):
            selected = [row[i] for row in rows]
            result.append(dict(task=task,arm=arm,paired=len(rows),
                fixed97=sum(r["baseline_success"] for r in selected),success=sum(r["success"] for r in selected),
                rescued=sum(r["success"] and not r["baseline_success"] for r in selected),
                lost=sum(r["baseline_success"] and not r["success"] for r in selected),
                entered=sum(r["entered"] for r in selected),
                primitive_completed=sum(r["final_primitive"]=="completed" for r in selected),
                high_plans=sum(len(r["plans150"]) for r in selected)))
    return result

if __name__ == "__main__":
    print(json.dumps(summary(),indent=2))
