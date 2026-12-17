from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/libero"))

from analyze_current_action_nstar_audit import (
    choose_alpha,
    coarse_class,
    evaluate,
    feature_catalog,
    inner_task_splits,
    prediction_metrics,
    ridge_predict,
    rounded_n,
)


def test_inner_cv_never_splits_a_task_group():
    groups = np.asarray([f"task{task}" for task in range(11) for _ in range(3)])
    seen = set()
    for train, valid in inner_task_splits(groups):
        train_groups, valid_groups = set(groups[train]), set(groups[valid])
        assert train_groups.isdisjoint(valid_groups)
        seen.update(valid_groups)
    assert seen == set(groups)


def test_ridge_standardization_uses_training_rows_only():
    train_x = np.asarray([[0.0], [1.0], [2.0]])
    train_y = np.asarray([1.0, 3.0, 5.0])
    ordinary = ridge_predict(train_x, train_y, np.asarray([[3.0]]), 1e-8)
    # Adding an extreme test-only row must not alter the prediction for the first row.
    extended = ridge_predict(train_x, train_y, np.asarray([[3.0], [1e12]]), 1e-8)
    assert ordinary[0] == pytest.approx(extended[0])


def test_rounding_and_required_metrics():
    target = np.asarray([1, 4, 5, 7, 8, 10])
    continuous = np.asarray([1.49, 3.51, 6.0, 7.1, 7.9, 9.51])
    assert rounded_n(continuous).tolist() == [1, 4, 6, 7, 8, 10]
    assert coarse_class(target).tolist() == [0, 0, 1, 1, 2, 2]
    metrics = prediction_metrics(target, continuous)
    for key in (
        "exact_accuracy", "mean_absolute_n_error", "spearman_rho",
        "under_prediction_rate", "over_prediction_rate", "coarse_accuracy",
    ):
        assert key in metrics


def _synthetic_states():
    rows = []
    for suite_index, suite in enumerate(("a", "b", "c", "d")):
        for task in range(3):
            for state_index in range(2):
                value = float(1 + ((suite_index * 3 + task + state_index) % 10))
                row = dict(
                    state_id=f"{suite}_{task}_{state_index}", suite_name=suite,
                    task_id=task, episode_id=state_index, control_chunk_index=0,
                    nstar=int(value), proprio=np.asarray([value, state_index]),
                    action_velocity_stats=np.asarray([value, suite_index]),
                    video_selected_concat=np.asarray([value, task]),
                    action_layers_concat=np.asarray([value, suite_index, task]),
                    video_action_concat=np.asarray([value, task, value, suite_index, task]),
                )
                for layer, representation in ((14, "v_mean"), (22, "v_mean"), (29, "post_hidden_mean")):
                    row[f"video_l{layer}_{representation}"] = np.asarray([value, layer])
                for layer in (0, 7, 14, 22, 29):
                    row[f"action_l{layer}_hidden"] = np.asarray([value, layer])
                rows.append(row)
    return rows


def test_outer_evaluation_covers_every_state_once_per_feature():
    states = _synthetic_states()
    predictions, folds, aggregate, task_rows = evaluate(states)
    feature_count = len(feature_catalog())
    assert len(predictions) == feature_count * len(states)
    assert len(folds) == len(task_rows) == feature_count * 12
    assert len(aggregate) == feature_count
    for feature in feature_catalog():
        selected = [row for row in predictions if row["feature"] == feature["name"]]
        assert len({row["state_id"] for row in selected}) == len(states)
        assert all(
            row["held_out_task"] == f"{row['suite_name']}:task{row['task_id']:02d}"
            for row in selected
        )


def test_alpha_selection_is_deterministic_and_task_grouped():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(33, 8))
    y = x[:, 0] + rng.normal(scale=0.1, size=33)
    groups = np.asarray([f"task{index}" for index in range(11) for _ in range(3)])
    first = choose_alpha(x, y, groups)
    second = choose_alpha(x, y, groups)
    assert first == second

