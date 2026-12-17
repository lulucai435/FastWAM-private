"""Check exact scene pairing and count every changed mask bit against fixed68."""
import os
import sys

from worker import ROOT, read, sha, validate_scenes

sys.path.insert(0, str(ROOT / "routes"))
from common import bank, existing_pair, pair_path


def main():
    previous = ROOT.parent / "fixed68_all50_20261202_v1"
    os.environ["SR_ARM"] = "fixed60"
    assert sha(ROOT / "COHORT.json") == sha(previous / "COHORT.json")
    cohort = read(ROOT / "COHORT.json")
    reference = read(previous / "paired_latency_final500.json")
    assert reference["paired"] == len(reference["cases"]) == 500
    hashes = {(c["task"], c["scene"]): c["pair_sha256"] for c in reference["cases"]}
    reference_mask = read(previous / "bank/SCHEDULES.json")["by_budget"]["68"]["mask"]
    assert len(cohort["tasks"]) == 50 and len(hashes) == 500
    for task, scenes in cohort["tasks"].items():
        assert len(scenes) == 10
        validate_scenes(cohort, task)
        mask = bank(task, "fixed60")[60]["mask"]
        assert mask[0] == reference_mask[0] and mask[9] == reference_mask[9]
        for step in range(1, 9):
            assert all(mask[step]) and reference_mask[step].count(False) == 1
        for row in scenes:
            index = row["scene"]
            assert row["pair_sha256"] == hashes[task, index] == sha(pair_path(task, index))
            assert existing_pair(task, index)["scene_seed"] == row["seed"]
    print("Verified fixed60 mask, eight removed refreshes, and all 500 paired scenes.", flush=True)


if __name__ == "__main__":
    main()
