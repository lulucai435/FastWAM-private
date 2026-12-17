"""Small CPU selectors and budget controls; no model/GPU or test-label access.

This module intentionally is not named selectors.py (a Python stdlib module).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

METHODS = ("input_only", "prefix_control", "plus_world", "motion_gate")
TARGETS = (138, 150)
ALPHAS = (0.1, 1.0, 10.0)
FEATURE_GROUPS = {
    "input_only": ("input",),
    "prefix_control": ("input", "prefix"),
    "plus_world": ("input", "prefix", "world"),
}


def finite_array(value, ndim=None):
    array = np.asarray(value, dtype=np.float64)
    if (ndim is not None and array.ndim != ndim) or not np.isfinite(array).all():
        raise ValueError("Invalid shape or non-finite numeric input")
    return array


def feature_matrix(features, method):
    parts = [finite_array(features[group], 2) for group in FEATURE_GROUPS[method]]
    if len({len(x) for x in parts}) != 1:
        raise ValueError("Feature row counts differ")
    return np.concatenate(parts, axis=1)


def ridge_fit(x, y, alpha):
    x, y = finite_array(x, 2), finite_array(y, 2)
    if not len(x) or len(x) != len(y) or alpha <= 0:
        raise ValueError("Invalid ridge training data or alpha")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    z = (x - mean) / scale
    intercept = y.mean(axis=0)
    centered = y - intercept
    # The world vector has 960 columns; use the dual system when N < P.
    if z.shape[1] > z.shape[0]:
        coef = z.T @ np.linalg.solve(z @ z.T + alpha * np.eye(len(z)), centered)
    else:
        coef = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ centered)
    return dict(alpha=float(alpha), mean=mean.tolist(), scale=scale.tolist(),
                coef=coef.tolist(), intercept=intercept.tolist(),
                training_rows=len(x), training_features=x.shape[1],
                standardizer_fit_scope="training_rows_only")


def ridge_predict(model, x):
    x = finite_array(x, 2)
    mean, scale = np.asarray(model["mean"]), np.asarray(model["scale"])
    if x.shape[1] != len(mean) or (scale <= 0).any():
        raise ValueError("Prediction feature dimension mismatch")
    return (x - mean) / scale @ np.asarray(model["coef"]) + np.asarray(model["intercept"])


def select_alpha_group_cv(x, y, groups, alphas=ALPHAS):
    """Leave one TRAIN task out, refitting the standardizer in every fold."""
    x, y, groups = finite_array(x, 2), finite_array(y, 2), np.asarray(groups)
    unique = sorted(set(groups.tolist()), key=str)
    if len(unique) < 3 or len(groups) != len(x):
        raise ValueError("Task-group CV needs at least three training tasks")
    records = []
    for alpha in alphas:
        folds = []
        for group in unique:
            hold = groups == group
            model = ridge_fit(x[~hold], y[~hold], alpha)
            loss = float(np.mean((ridge_predict(model, x[hold]) - y[hold]) ** 2))
            folds.append(dict(held_out_task=str(group), rows=int(hold.sum()), mse=loss))
        records.append(dict(alpha=float(alpha), task_macro_mse=float(np.mean([v["mse"] for v in folds])), folds=folds))
    selected = min(records, key=lambda row: (row["task_macro_mse"], -row["alpha"]))
    return selected["alpha"], records


def choose_actions(predicted_gain, costs, penalty):
    """Maximize predicted reference-minus-candidate RMSE minus lambda*calls.

    No monotonicity assumption: a cheaper candidate can have greater gain.
    Equal utilities choose the cheaper candidate, then its original index.
    """
    gains, costs = finite_array(predicted_gain, 2), finite_array(costs, 1)
    if gains.shape[1] != len(costs) or penalty < 0 or not np.isfinite(penalty):
        raise ValueError("Invalid allocation input")
    order = np.lexsort((np.arange(len(costs)), costs))
    utility = gains[:, order] - float(penalty) * costs[order]
    return order[np.argmax(utility, axis=1)]


def penalty_candidates(predicted_gain, costs):
    gains, costs = finite_array(predicted_gain, 2), finite_array(costs, 1)
    points = {0.0}
    for i in range(len(costs)):
        for j in range(i + 1, len(costs)):
            if costs[i] == costs[j]:
                continue
            values = (gains[:, i] - gains[:, j]) / (costs[i] - costs[j])
            for value in values[values >= 0]:
                # Evaluate both sides, including deterministic ties.
                points.add(float(value))
                points.add(float(np.nextafter(value, np.inf)))
    maximum = max(points)
    points.add(float(maximum + max(1e-9, abs(maximum) * 1e-9)))
    ordered = sorted(points)
    # An interior point avoids relying on one-ULP changes surviving the
    # utility multiply/subtract at a numerical tie.
    points.update(float(a + (b - a) / 2) for a, b in zip(ordered, ordered[1:]) if b > a)
    return sorted(points)


def tune_penalty(predicted_gain, validation_errors, costs, target):
    errors, costs = finite_array(validation_errors, 2), finite_array(costs, 1)
    if predicted_gain.shape != errors.shape or costs.min() > target:
        raise ValueError("Invalid or infeasible validation budget")
    feasible, seen = [], set()
    for penalty in penalty_candidates(predicted_gain, costs):
        choices = choose_actions(predicted_gain, costs, penalty)
        key = choices.tobytes()
        if key in seen:
            continue
        seen.add(key)
        mean_cost = float(costs[choices].mean())
        if mean_cost <= target + 1e-10:
            feasible.append(dict(penalty=penalty, validation_mean_calls=mean_cost,
                                 validation_mean_rmse=float(errors[np.arange(len(errors)), choices].mean()),
                                 validation_counts=np.bincount(choices, minlength=len(costs)).tolist()))
    if not feasible:
        raise ValueError("No feasible validation policy")
    selected = min(feasible, key=lambda r: (r["validation_mean_rmse"], r["validation_mean_calls"], r["penalty"]))
    return dict(selected, target=int(target), fit_scope="validation_only", feasible_unique_policies=len(feasible),
                budget_policy="At most target on validation; never spend just to fill the budget; test penalty stays frozen.")


def motion_choices(motion, config, low_index, high_index):
    motion = finite_array(motion, 1)
    if config["mode"] == "always_low":
        return np.full(len(motion), low_index, dtype=np.int64)
    if config["mode"] == "always_high":
        return np.full(len(motion), high_index, dtype=np.int64)
    if config["mode"] == "three_level":
        high = np.ones(len(motion), bool) if config["high_all"] else (
            np.zeros(len(motion), bool) if config["high_threshold"] is None else motion <= config["high_threshold"])
        middle = np.ones(len(motion), bool) if config["middle_all"] else (
            np.zeros(len(motion), bool) if config["middle_threshold"] is None else motion <= config["middle_threshold"])
        return np.where(high, high_index, np.where(middle, config["middle_index"], low_index))
    return np.where(motion <= config["threshold"], high_index, low_index)


def tune_motion_gate(motion, errors, costs, target):
    motion, errors, costs = finite_array(motion, 1), finite_array(errors, 2), finite_array(costs, 1)
    if len(costs) != 3 or len(set(costs)) != 3:
        raise ValueError("The motion baseline requires the three fixed cost tiers")
    low, middle, high = map(int, np.argsort(costs, kind="stable"))
    cuts = [None] + np.unique(motion).astype(float).tolist() + [None]
    options = []
    for high_cut in range(len(cuts)):
        for middle_cut in range(high_cut, len(cuts)):
            options.append(dict(mode="three_level", high_threshold=cuts[high_cut],
                middle_threshold=cuts[middle_cut], high_all=high_cut == len(cuts) - 1,
                middle_all=middle_cut == len(cuts) - 1, low_index=low, middle_index=middle, high_index=high,
                finite_threshold_count=int(cuts[high_cut] is not None) + int(cuts[middle_cut] is not None)))
    eligible = []
    for option in options:
        choices = motion_choices(motion, option, low, high)
        mean_cost = float(costs[choices].mean())
        if mean_cost <= target + 1e-10:
            eligible.append(dict(option,
                                 validation_mean_calls=mean_cost,
                                 validation_mean_rmse=float(errors[np.arange(len(errors)), choices].mean())))
    selected = min(eligible, key=lambda r: (r["validation_mean_rmse"], r["validation_mean_calls"], r["finite_threshold_count"],
                                           str(r["high_threshold"]), str(r["middle_threshold"])))
    return dict(selected, target=int(target), fit_scope="validation_only",
                direction="low_motion_more_compute", motion_definition="step0_clean0_joint_step_rms8_normalized_coordinates",
                search="All ordered pairs of validation motion cutpoints, with all three constant tiers and a skipped middle tier allowed; direction is never reversed.",
                not_physical_end_effector_motion=True, not_a_reproduction_of_realtimewam_gate=True)


def optimal_state_blind(errors, costs, target):
    """Best distribution independent of state under an EXPECTED cost limit."""
    errors, costs = finite_array(errors, 2), finite_array(costs, 1)
    result = linprog(errors.mean(axis=0), A_ub=costs[None, :], b_ub=[target],
                     A_eq=np.ones((1, len(costs))), b_eq=[1.0], bounds=(0, 1), method="highs")
    if not result.success:
        raise ValueError(f"State-blind mixture infeasible: {result.message}")
    p = np.maximum(result.x, 0.0)
    p /= p.sum()
    return dict(probabilities=p.tolist(), expected_mean_calls=float(p @ costs),
                fit_mean_rmse=float(p @ errors.mean(axis=0)),
                optimality="Linear-program optimum for the supplied split's mean errors and expected calls; not SR.")


class OracleBudgetTable:
    """Exact integer-call DP for an offline, unimplementable error oracle.

    With fixed candidates the cheapest call count can be subtracted per state.
    The table supports every requested budget without refitting a selector.
    """
    def __init__(self, errors, costs, max_total_calls):
        self.errors, self.costs = finite_array(errors, 2), np.asarray(costs, dtype=np.int64)
        if not np.array_equal(self.costs, costs) or self.errors.shape[1] != len(costs):
            raise ValueError("Oracle requires integer fixed candidate costs")
        self.base = int(self.costs.min())
        self.n = len(self.errors)
        self.capacity = min(int(max_total_calls) - self.n * self.base,
                            self.n * int(self.costs.max() - self.base))
        if self.capacity < 0:
            raise ValueError("Oracle budget infeasible")
        dp = np.full(self.capacity + 1, np.inf)
        dp[0] = 0.0
        self.trace = np.full((self.n, self.capacity + 1), -1, dtype=np.int8)
        order = np.lexsort((np.arange(len(costs)), self.costs))
        for row in range(self.n):
            current = np.full_like(dp, np.inf)
            for arm in order:
                delta = int(self.costs[arm] - self.base)
                if delta > self.capacity:
                    continue
                proposal = dp[:self.capacity + 1 - delta] + self.errors[row, arm]
                view = current[delta:]
                better = proposal < view
                view[better] = proposal[better]
                self.trace[row, delta:][better] = arm
            dp = current
        self.final = dp

    def choose(self, total_calls):
        capacity = min(int(total_calls) - self.n * self.base, self.capacity)
        if capacity < 0:
            raise ValueError("Oracle budget infeasible")
        remaining = int(np.argmin(self.final[:capacity + 1]))
        choices = np.empty(self.n, dtype=np.int64)
        for row in range(self.n - 1, -1, -1):
            arm = int(self.trace[row, remaining])
            if arm < 0:
                raise ValueError("Oracle traceback failed")
            choices[row] = arm
            remaining -= int(self.costs[arm] - self.base)
        assert remaining == 0 and self.costs[choices].sum() <= total_calls
        return choices


def load_frozen_fit(directory):
    directory = Path(directory)
    receipt = json.loads((directory / "FIT_COMPLETE.json").read_text())
    if receipt.get("schema_version") != 1 or receipt.get("test_accessed") is not False:
        raise ValueError("Invalid frozen-fit receipt")
    for filename, expected in receipt["files"].items():
        if hashlib.sha256((directory / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen-fit hash mismatch: {filename}")
    fit = json.loads((directory / "FIT.json").read_text())
    if fit.get("test_accessed") is not False:
        raise ValueError("Fit accessed test data")
    for key in ("development_dataset_sha256", "feature_contract_sha256", "candidate_source_sha256"):
        if receipt.get(key) != fit.get(key):
            raise ValueError(f"Fit receipt identity mismatch: {key}")
    development = Path(fit["development_dataset_path"])
    for filename, expected in fit["development_dataset_sha256"].items():
        if hashlib.sha256((development / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Development dataset changed after fitting: {filename}")
    for filename, expected in fit["source_hashes"].items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Selector executable changed after fitting: {filename}")
    return fit


def predict_one(fit, features, method, target):
    """Decision-prefix-only interface consumed by the GPU replay validator."""
    target = str(int(target))
    config = fit["policy_configs"][method][target]
    if method == "motion_gate":
        selected = motion_choices([features["motion"]], config,
                                  config["low_index"], config["high_index"])[0]
    else:
        arrays = {group: finite_array(features[group], 1)[None, :]
                  for group in FEATURE_GROUPS[method]}
        gains = ridge_predict(fit["models"][method], feature_matrix(arrays, method))
        selected = choose_actions(gains, fit["candidate_costs"], config["penalty"])[0]
    return fit["candidate_names"][int(selected)]
