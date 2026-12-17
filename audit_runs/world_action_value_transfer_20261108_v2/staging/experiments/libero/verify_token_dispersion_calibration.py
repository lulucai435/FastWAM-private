"""Read-only provenance and independent threshold/prediction completion gate."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify(raw: Path, analysis: Path):
    inventory = json.loads((raw / "primary_inventory.json").read_text())
    rows = csv_rows(raw / "states.csv")
    expected = {r["state_id"]: r for r in inventory}
    actual = {r["state_id"]: r for r in rows}
    assert len(inventory) == len(expected) == len(rows) == len(actual) == 550
    assert set(expected) == set(actual)
    marker = json.loads((raw / "RAW_COMPLETE.json").read_text())
    assert marker["states"] == 550 and marker["primary_delta"] == .01
    assert marker["action_nfe_per_state"] == 1
    assert not marker["oracle_sweep_rerun"] and not marker["environment_execution"]
    for identity, row in actual.items():
        original = expected[identity]
        assert int(row["nstar"]) == original["nstar"]
        for key in ("suite", "task_id", "episode_id", "chunk"):
            assert str(row[key]) == str(original[key])
        metadata = json.loads((raw / "metadata" / (identity + ".json")).read_text())
        assert metadata["actual_action_nfe"] == 1 and metadata["sigma"] == 1
        assert metadata["oracle_sweep_rerun"] is False
        for key in ("episode_sha256", "observation_sha256", "noise_hash"):
            assert metadata[key] == original[key]
        assert float(row["score"]) == metadata["row"]["score"]
        assert np.isfinite(float(row["score"]))
    splits = json.loads((analysis / "splits.json").read_text())
    assert len(splits) == 6
    checked_tables, checked_predictions = 0, 0
    for split in splits:
        name = split["split"]
        cal_tasks = {tuple(x) for x in split["calibration_tasks"]}
        test_tasks = {tuple(x) for x in split["test_tasks"]}
        assert not cal_tasks & test_tasks
        assert len(cal_tasks) == (4 if name.startswith("4cal") else 8)
        assert len(cal_tasks | test_tasks) == 12
        calibration = [r for r in rows if (r["suite"], int(r["task_id"])) in cal_tasks]
        test = [r for r in rows if (r["suite"], int(r["task_id"])) in test_tasks]
        assert len(calibration) == split["calibration_states"]
        assert len(test) == split["test_states"]
        prediction_rows = csv_rows(analysis / f"{name}_label_blind_predictions.csv")
        predictions = {(r["method"], r["state_id"]): int(r["allocated_n"]) for r in prediction_rows}
        assert len(predictions) == len(prediction_rows) == len(test) * 14
        assert all("nstar" not in r for r in prediction_rows)
        for coverage in (.8, .9, .95):
            method = f"lookup_{int(coverage * 100)}"
            payload = json.loads((analysis / f"{name}_{method}_frozen.json").read_text())
            digest = payload.pop("sha256")
            assert hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest() == digest
            assert {tuple(x) for x in payload["calibration_tasks"]} == cal_tasks
            score = np.array([float(r["score"]) for r in calibration])
            label = np.array([int(r["nstar"]) for r in calibration])
            minimum = payload["minimum_accepted"]
            previous = -np.inf
            assert [t["n"] for t in payload["table"]] == list(range(1, 11))
            for threshold in payload["table"][:-1]:
                n = threshold["n"]
                # Independently enumerate complete score groups using masks,
                # not the fitting code's sorted cumulative-prefix algorithm.
                acceptable = [float(s) for s in np.unique(score)
                              if np.count_nonzero(score <= s) >= minimum
                              and np.count_nonzero((score <= s) & (label > n))
                              <= (1 - coverage) * np.count_nonzero(score <= s) + 1e-12]
                theta = max(acceptable) if acceptable else -np.inf
                assert theta >= previous
                previous = theta
                if acceptable:
                    assert threshold["status"] == "enabled" and threshold["theta"] == theta
                    mask = score <= theta
                    assert threshold["accepted"] == int(mask.sum())
                    assert threshold["under_count"] == int(np.sum(label[mask] > n))
                    assert threshold["calibration_under_rate"] == float(np.mean(label[mask] > n))
                else:
                    assert threshold["status"] == "disabled" and threshold["theta"] is None
                    assert threshold["accepted"] == 0
            fallback = payload["table"][-1]
            assert fallback["theta"] == "+inf" and fallback["accepted"] == len(calibration)
            for row in test:
                score_value = float(row["score"])
                predicted = next(t["n"] for t in payload["table"]
                                 if t["status"] == "fallback" or
                                 (t["status"] == "enabled" and score_value <= t["theta"]))
                assert predictions[(method, row["state_id"])] == predicted
                checked_predictions += 1
            checked_tables += 1
        median = int(np.ceil(np.median([int(r["nstar"]) for r in calibration])))
        for row in test:
            assert predictions[("calibration_median", row["state_id"])] == median
            for n in range(1, 11):
                assert predictions[(f"fixed_{n}", row["state_id"])] == n
        assert (analysis / f"{name}_frontier.png").stat().st_size > 1000
    assert checked_tables == 18
    return {"primary_states": 550, "frozen_tables_verified": checked_tables,
            "heldout_lookup_predictions_verified": checked_predictions,
            "split_count": 6, "primary_delta": .01}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--analysis", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(verify(args.raw, args.analysis), indent=2))
