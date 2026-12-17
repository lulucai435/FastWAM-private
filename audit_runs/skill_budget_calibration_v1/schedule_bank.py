"""The skill selector chooses a budget; every skill uses the same mask at that budget."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path


AUDIT = Path(__file__).resolve().parent.parent
TABLE = AUDIT / "task_terminal97_all50_20261125_v1/calibration/tables/shared50.npy"
BANKS = {
    60: AUDIT / "fixed60_all50_20261203_v1/bank/SCHEDULES.json",
    68: AUDIT / "fixed68_all50_20261202_v1/bank/SCHEDULES.json",
    97: AUDIT / "fixed68_all50_20261202_v1/bank/SCHEDULES.json",
    150: AUDIT / "gripper_dynamic500_20261204_v1/bank/SCHEDULES.json",
}


def mask_digest(mask):
    return hashlib.sha256(json.dumps(mask, separators=(",", ":")).encode()).hexdigest()


@lru_cache(None)
def schedules():
    table_sha = hashlib.sha256(TABLE.read_bytes()).hexdigest()
    result = {}
    for budget, path in BANKS.items():
        bank = json.loads(path.read_text())
        if budget != 60:
            assert bank["calibration"]["table_sha256"] == table_sha
        row = bank["by_budget"][str(budget)]
        mask = row["mask"]
        assert len(mask) == 10 and all(len(s) == 30 and all(type(v) is bool for v in s) for s in mask)
        counts = [s.count(False) for s in mask]
        assert row["prefix_layers"] == 0 and counts[0] == counts[-1] == 30
        assert budget == sum(counts) and counts == row["calls_per_step"]
        assert budget == 60 or min(counts) >= 1
        assert mask_digest(mask) == row["mask_sha256"]
        result[budget] = row
    dense = [[False] * 30 for _ in range(10)]
    result[300] = dict(mask=dense, calls_per_step=[30] * 10, total_calls=300,
                       prefix_layers=0, mask_sha256=mask_digest(dense))
    return result
