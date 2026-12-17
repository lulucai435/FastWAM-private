import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/libero"))
from calibrate_token_dispersion import fit_table, allocate, metrics, balanced_splits, run, SUITES


def test_tied_scores_are_not_split():
    table = fit_table([1, 1, 2], [2, 10, 10], .9, min_accepted=1)
    assert table[1]["status"] == "disabled"
    assert np.array_equal(allocate([1, 2, 3], table), [10, 10, 10])


def test_largest_valid_prefix_not_first_violation():
    table = fit_table(np.arange(20), [10] + [2] * 19, .9, min_accepted=10)
    assert table[1]["theta"] == 19
    assert table[1]["accepted"] == 20
    assert table[1]["calibration_under_rate"] == .05
    assert table[0]["status"] == "disabled"


def test_thresholds_are_monotone_and_inclusive():
    table = fit_table(np.arange(100), np.repeat(np.arange(1, 11), 10), .9)
    theta = [-np.inf if r["theta"] is None else r["theta"] for r in table[:-1]]
    assert np.all(np.diff(theta) >= 0)
    assert allocate([table[0]["theta"]], table)[0] == 1
    assert allocate([1e20], table)[0] == 10


def test_exact_coverage_boundary_and_support():
    table = fit_table(range(10), [2] * 9 + [3], .9)
    assert table[1]["accepted"] == 10
    assert table[1]["calibration_under_rate"] == .1
    assert fit_table(range(9), [2] * 9, .9)[1]["status"] == "disabled"


def test_deficit_metrics_are_conditional():
    result = metrics([2, 3, 10, 4], [5, 4, 2, 4])
    assert result["under_rate"] == .5
    assert result["over_rate"] == .25
    assert result["exact_rate"] == .25
    assert result["under_mean_deficit"] == 2
    assert result["under_fraction_deficit_ge2"] == .5
    assert result["mean_deficit_all_states"] == 1


def test_balanced_task_splits():
    splits = list(balanced_splits())
    assert len(splits) == 6
    assert [len(ids) for _, ids in splits] == [1, 1, 1, 2, 2, 2]
    for _, ids in splits:
        assert not ids & (set(range(3)) - ids)


def test_rejects_invalid_scores():
    with pytest.raises(ValueError):
        fit_table([np.nan], [1])


def test_end_to_end_artifacts_and_matched_comparison(tmp_path):
    import csv
    import json
    rows = [{"state_id": f"{suite}/{task}/{i}", "suite": suite, "task_id": task,
             "episode_id": 0, "chunk": i, "score": float(i), "nstar": 2 + i // 2}
            for suite in SUITES for task in range(3) for i in range(10)]
    result = run(rows, tmp_path)
    assert len(result) == 6 * 15
    assert len(list(tmp_path.glob("*_frozen.json"))) == 18
    assert len(list(tmp_path.glob("*_frontier.png"))) == 6
    split = json.loads((tmp_path / "splits.json").read_text())[0]
    assert len(split["calibration_tasks"]) == 4 and len(split["test_tasks"]) == 8
    with (tmp_path / "matched_4_vs_8.csv").open() as f:
        comparisons = list(csv.DictReader(f))
    assert len(comparisons) == 3 * 2 * 3 * 2
    with (tmp_path / "4cal_A_label_blind_predictions.csv").open() as f:
        assert "nstar" not in next(csv.DictReader(f))
    from report_token_dispersion_calibration import report
    report(tmp_path)
    text = (tmp_path / "REPORT.md").read_text()
    assert "closed-loop success" in text
    assert "4cal_A" in text and "8cal_hold2" in text
    assert "never pooled" in text
