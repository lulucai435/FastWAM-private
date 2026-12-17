"""CPU-only causal cumulative-budget governor and explicitly offline controls."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np


def stable_seed(seed, *labels):
    payload = "|".join([str(seed), *map(str, labels)]).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def task_name(row):
    return str(row.get("task_name", row.get("task_index")))


def fixed_orders(rows, seed):
    """Metadata-only sensitivity orders, shared by all policies and budgets."""
    rng = np.random.default_rng(seed)
    names = sorted({task_name(row) for row in rows})
    rng.shuffle(names)
    groups = []
    for name in names:
        group = np.asarray([i for i, row in enumerate(rows) if task_name(row) == name], dtype=int)
        rng.shuffle(group)
        groups.append(group.tolist())
    interleaved = [group[position] for position in range(max(map(len, groups)))
                   for group in groups if position < len(group)]
    assert sorted(interleaved) == list(range(len(rows)))
    return {"source_order": list(range(len(rows))), "seeded_task_interleaved": interleaved}


@dataclass
class Ledger:
    target: int
    costs: np.ndarray
    completed: int = 0
    spent: int = 0

    def __post_init__(self):
        original = np.asarray(self.costs)
        self.costs = original.astype(np.int64)
        if not np.array_equal(original, self.costs) or self.target < self.costs.min():
            raise ValueError("Integer candidate costs and a feasible per-request budget are required")
        if self.completed != 0 or self.spent != 0:
            raise ValueError("Every declared order starts with zero credit and no borrowing")

    def choose(self, utilities):
        utilities = np.asarray(utilities, dtype=np.float64)
        if utilities.shape != self.costs.shape or not np.isfinite(utilities).all():
            raise ValueError("One finite utility per candidate is required")
        order = np.lexsort((np.arange(len(self.costs)), self.costs))
        preferred = int(order[np.argmax(utilities[order])])
        available = self.target * (self.completed + 1) - self.spent
        feasible = order[self.costs[order] <= available]
        if not len(feasible):
            raise ValueError("No feasible continuation; previous prefix budget was violated")
        selected = int(feasible[np.argmax(utilities[feasible])])
        spent_before = self.spent
        self.completed += 1
        self.spent += int(self.costs[selected])
        assert self.spent <= self.target * self.completed
        return dict(position=self.completed - 1, preferred_index=preferred, chosen_index=selected,
                    available_calls_before=available, spent_before=spent_before,
                    calls=int(self.costs[selected]), cumulative_calls=self.spent,
                    cumulative_budget=self.target * self.completed,
                    credit_after=self.target * self.completed - self.spent,
                    forced_downgrade=bool(preferred != selected),
                    downgraded_calls=int(self.costs[preferred] - self.costs[selected]))


def replay(utilities, costs, target):
    ledger = Ledger(int(target), np.asarray(costs))
    records = [ledger.choose(row) for row in utilities]
    selected = np.asarray([row["chosen_index"] for row in records], dtype=int)
    return selected, records


def prefix_feasible(choices, costs, target):
    choices = np.asarray(choices, dtype=int)
    spent = np.cumsum(np.asarray(costs)[choices], axis=-1)
    return np.all(spent <= target * np.arange(1, choices.shape[-1] + 1), axis=-1)


def random_histogram(errors, observed, costs, target, tasks, *, within_task,
                     seed, wanted=1000, max_attempts=50000):
    """Uniform permutations conditioned on every prefix being budget feasible.

    These draws use the full observed histogram, so they are OFFLINE controls,
    even after passing the prefix inequalities. They are never online policies.
    """
    errors, observed, costs = np.asarray(errors), np.asarray(observed, int), np.asarray(costs, int)
    n, arms = errors.shape
    tasks = np.asarray(tasks)
    groups = [np.flatnonzero(tasks == name) for name in sorted(set(tasks))] if within_task else [np.arange(n)]
    expected_unconditioned = np.empty(n)
    for group in groups:
        p = np.bincount(observed[group], minlength=arms) / len(group)
        expected_unconditioned[group] = errors[group] @ p
    rng = np.random.default_rng(seed)
    accepted, attempts, unconditioned_means = [], 0, []
    while len(accepted) < wanted and attempts < max_attempts:
        batch_size = min(256, max_attempts - attempts)
        permutations = np.tile(observed, (batch_size, 1))
        for group in groups:
            ordering = np.argsort(rng.random((batch_size, len(group))), axis=1, kind="stable")
            permutations[:, group] = observed[group][ordering]
        valid = np.flatnonzero(prefix_feasible(permutations, costs, target))
        needed = wanted - len(accepted)
        consumed = int(valid[needed - 1] + 1) if len(valid) >= needed else batch_size
        valid = valid[valid < consumed]
        attempts += consumed
        unconditioned_means.extend(errors[np.arange(n)[None, :], permutations[:consumed]].mean(axis=1).tolist())
        accepted.extend(permutations[valid].tolist())
    values = errors[np.arange(n), observed]
    result = dict(within_task=within_task, requested_accepted=wanted, max_attempts=max_attempts,
                  attempts=attempts, accepted=len(accepted), reached_requested_count=len(accepted) == wanted,
                  acceptance_fraction=len(accepted) / attempts if attempts else None,
                  histogram=np.bincount(observed, minlength=arms).tolist(), total_calls=int(costs[observed].sum()),
                  unconditioned_exact_expected_mean_rmse=float(expected_unconditioned.mean()),
                  observed_minus_unconditioned_expected=float(np.mean(values - expected_unconditioned)),
                  unconditioned_assignment_interval95=np.quantile(unconditioned_means[:wanted], [.025, .975]).tolist() if unconditioned_means else None,
                  unconditioned_interval_draws=min(wanted, len(unconditioned_means)),
                  causal_policy=False,
                  scope="Offline uniform same-histogram permutations, optionally conditioned on all cumulative prefix budgets. Histogram and task-block membership use the full recorded sequence; feasibility is not causality. Intervals describe allocation randomness, not generalization or SR.")
    if not accepted:
        result.update(prefix_feasible_expected_mean_rmse=None, prefix_feasible_assignment_interval95=None,
                      observed_minus_prefix_feasible_expected=None, unique_accepted_assignments=0,
                      per_state_conditional_expected_rmse=None)
        return result
    accepted = np.asarray(accepted, dtype=int)
    assert prefix_feasible(accepted, costs, target).all()
    assert np.all(np.sort(accepted, axis=1) == np.sort(observed))
    if within_task:
        assert all(np.all(np.sort(accepted[:, group], axis=1) == np.sort(observed[group])) for group in groups)
    sampled = errors[np.arange(n)[None, :], accepted]
    per_state = sampled.mean(axis=0)
    result.update(prefix_feasible_expected_mean_rmse=float(sampled.mean()),
                  prefix_feasible_assignment_interval95=np.quantile(sampled.mean(axis=1), [.025, .975]).tolist(),
                  observed_minus_prefix_feasible_expected=float(values.mean() - sampled.mean()),
                  unique_accepted_assignments=len({row.tobytes() for row in accepted}),
                  per_state_conditional_expected_rmse=per_state.tolist(), every_accepted_prefix_verified=True)
    return result


def offline_oracle(errors, costs, target, *, require_prefix=True):
    """Exact DP with full error-label knowledge; explicitly NOT an online rule."""
    errors, costs = np.asarray(errors, float), np.asarray(costs, int)
    n, arms = errors.shape
    base = int(costs.min())
    capacity = int(target) * n - base * n
    if capacity < 0:
        raise ValueError("Infeasible oracle budget")
    dp = np.full(capacity + 1, np.inf)
    dp[0] = 0.
    trace = np.full((n, capacity + 1), -1, dtype=np.int8)
    order = np.lexsort((np.arange(arms), costs))
    for row in range(n):
        current = np.full_like(dp, np.inf)
        for arm in order:
            delta = int(costs[arm] - base)
            if delta > capacity:
                continue
            proposal = dp[:capacity + 1 - delta] + errors[row, arm]
            view = current[delta:]
            better = proposal < view
            view[better] = proposal[better]
            trace[row, delta:][better] = arm
        if require_prefix:
            current[(int(target) - base) * (row + 1) + 1:] = np.inf
        dp = current
    remaining = int(np.argmin(dp))
    choices = np.empty(n, int)
    for row in range(n - 1, -1, -1):
        arm = int(trace[row, remaining])
        assert arm >= 0
        choices[row] = arm
        remaining -= int(costs[arm] - base)
    assert remaining == 0 and costs[choices].sum() <= target * n
    assert not require_prefix or bool(prefix_feasible(choices, costs, target))
    return choices
