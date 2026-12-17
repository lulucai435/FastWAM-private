"""Select a global skill-budget lookup on demos; evaluate the frozen lookup on new demos."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np

from demo_cohort import ROOT, read, sha, write
from skill_labels import SKILLS

BUDGETS = (60, 68, 97, 150)
METRICS = ("left_arm_rmse", "right_arm_rmse", "gripper_bit_disagreement", "gripper_transition_time")
MIN_EPISODES = 12
MIN_TASKS = 2
NEAR_TIE = 0.01
STATS = ROOT.parents[1] / "data/robotwin_h64_assets/release/robotwin_uncond_3cam_384_dataset_stats.json"


def grip_sequence(raw, closed):
    state = np.array(closed, dtype=bool, copy=True)
    bits = np.empty((8, 2), dtype=bool)
    for i, action in enumerate(raw):
        state = np.where(action <= 0.3, True, np.where(action >= 0.7, False, state))
        bits[i] = state
    return bits


def transitions(seq, first):
    before = np.concatenate(([first], seq[:-1]))
    return [(int(i), bool(seq[i])) for i in np.flatnonzero(before != seq)]


def time_error(ref, candidate):
    # Equal-direction transitions cost their displacement; an extra/missing event costs eight frames.
    n, m = len(ref), len(candidate)
    if n == 0 or m == 0:
        return float(n != m)
    table = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        table[i][0] = 8 * i
    for j in range(m + 1):
        table[0][j] = 8 * j
    for i, (t, direction) in enumerate(ref, 1):
        for j, (u, other) in enumerate(candidate, 1):
            shift = abs(t - u) if direction == other else 16
            table[i][j] = min(table[i-1][j] + 8, table[i][j-1] + 8, table[i-1][j-1] + shift)
    return min(1.0, table[n][m] / (8 * max(n, m)))


def metrics(actions, row, stats):
    assert actions.shape == (5, 8, 14) and np.isfinite(actions).all()
    d = actions[:-1].astype(np.float64) - actions[-1]
    left = np.sqrt(np.mean(d[:, :, :6] ** 2, axis=(1, 2)))
    right = np.sqrt(np.mean(d[:, :, 7:13] ** 2, axis=(1, 2)))
    hands = [6, 13]
    raw = actions[:, :, hands] * (np.asarray(stats["global_std"])[hands] + 1e-8) + np.asarray(stats["global_mean"])[hands]
    bits = np.stack([grip_sequence(seq, row["closed"]) for seq in raw])
    mismatch = np.mean(bits[:-1] != bits[-1], axis=(1, 2))
    events = [[transitions(seq[:, side], initial) for side, initial in enumerate(row["closed"])] for seq in bits]
    timing = [np.mean([time_error(events[-1][h], e[h]) for h in range(2)]) for e in events[:-1]]
    return np.stack([left, right, mismatch, timing], axis=1)


def measurements(split):
    cohort = read(ROOT / "DEMO_COHORT.json")
    stats = read(STATS)["action"]["default"]
    group = {s: [] for s in SKILLS}
    for r in cohort["states"]:
        if r["split"] != split:
            continue
        path = ROOT / "predictions" / split / f"ep{r['episode_index']:06d}_f{r['frame_index']:04d}.npz"
        with np.load(path, allow_pickle=False) as record:
            assert tuple(record["budgets"]) == (*BUDGETS, 300)
            group[r["skill"]].append(metrics(record["actions"], r, stats))
    arrays = {s: np.asarray(group[s]).reshape(-1, 4, 4) for s in SKILLS}
    return cohort["coverage"][split], arrays


def aggregate(policy, groups):
    n = sum(len(g) for g in groups.values())
    total = np.zeros(len(METRICS))
    calls = 0
    for skill, rows in groups.items():
        b = policy[skill]
        total += rows[:, BUDGETS.index(b), :].sum(axis=0)
        calls += b * len(rows)
    return calls / n, total / n


def summary(groups, coverage):
    result = {}
    for s, rows in groups.items():
        result[s] = dict(coverage=coverage[s], budgets={})
        for i, b in enumerate(BUDGETS):
            if len(rows):
                result[s]["budgets"][str(b)] = dict(zip(METRICS, rows[:, i, :].mean(axis=0).tolist()))
    return result


def scores(raw, scales, active):
    return float(np.mean(raw[active] / scales[active]))


def calibrate(groups, coverage):
    fixed = {s: 68 for s in SKILLS}
    _, scales = aggregate(fixed, groups)
    # Dimensions with identically zero error in all arms carry no information.
    active = np.array([any(np.any(g[:, :, k]) for g in groups.values()) for k in range(len(METRICS))])
    if not active.any():
        active[:] = True
    # If fixed68 is exact in one dimension, calibrate its unit with mean error across all scanned masks.
    means = np.concatenate(list(groups.values())).mean(axis=(0, 1))
    scales = np.where(scales > 0, scales, np.where(means > 0, means, 1.0))
    enabled = [s for s in SKILLS if s != "unknown" and coverage[s]["episodes"] >= MIN_EPISODES
               and coverage[s]["tasks"] >= MIN_TASKS]
    candidates = []
    for options in itertools.product(BUDGETS, repeat=len(enabled)):
        policy = dict(fixed, **dict(zip(enabled, options)))
        cost, raw = aggregate(policy, groups)
        candidates.append(dict(by_skill=policy, mean_budget=cost, loss=scores(raw, scales, active)))
    baseline_loss = scores(aggregate(fixed, groups)[1], scales, active)
    feasible = [c for c in candidates if c["mean_budget"] <= 68]
    best_loss = min(c["loss"] for c in feasible)
    tied = [c for c in feasible if c["loss"] <= best_loss + NEAR_TIE * baseline_loss + 1e-12]
    chosen = min(tied, key=lambda c: (c["mean_budget"], c["loss"], tuple(c["by_skill"].values())))
    frontier = []
    for c in sorted(candidates, key=lambda r: (r["mean_budget"], r["loss"])):
        if not frontier or c["loss"] < frontier[-1]["loss"] - 1e-12:
            frontier.append(c)
    write(ROOT / "CALIBRATION_CURVES.json", dict(metrics=METRICS, by_skill=summary(groups, coverage), pareto=frontier))
    return dict(**chosen, supported_skills=enabled, min_episodes=MIN_EPISODES, min_tasks=MIN_TASKS,
                near_tie_fraction_of_fixed68=NEAR_TIE, max_fit_mean_budget=68, metrics=METRICS,
                metric_scales=scales.tolist(), active_metrics=active.tolist(), baseline_loss=baseline_loss,
                cohort_sha256=sha(ROOT / "DEMO_COHORT.json"), scan_sha256=sha(ROOT / "runtime/scan_identity.json"),
                selector_sha256=sha(Path(__file__)), skill_labels_sha256=sha(ROOT / "skill_labels.py"),
                schedule_masks=read(ROOT / "runtime/scan_identity.json")["masks"])


def finish_split(split):
    coverage, groups = measurements(split)
    if split == "calibration":
        policy = calibrate(groups, coverage)
        path = ROOT / "POLICY.json"
        if path.exists():
            assert read(path) == json.loads(json.dumps(policy)), "Existing frozen policy differs from calibration"
        else:
            write(path, policy)
        print("Frozen budgets", policy["by_skill"], flush=True)
    else:
        policy = read(ROOT / "POLICY.json")
        assert policy["selector_sha256"] == sha(Path(__file__)) and policy["cohort_sha256"] == sha(ROOT / "DEMO_COHORT.json")
        strategies = {f"fixed{b}": {s: b for s in SKILLS} for b in BUDGETS}
        strategies["skill"] = policy["by_skill"]
        results = {}
        for name, strategy in strategies.items():
            cost, raw = aggregate(strategy, groups)
            loss = scores(raw, np.asarray(policy["metric_scales"]), np.asarray(policy["active_metrics"]))
            results[name] = dict(mean_budget=cost, loss=loss, metrics=dict(zip(METRICS, raw.tolist())))
        write(ROOT / "VALIDATION.json", dict(policy_sha256=sha(ROOT / "POLICY.json"),
              states=sum(len(g) for g in groups.values()), by_skill=summary(groups, coverage), strategies=results))
        print("Validation", results["skill"], flush=True)


if __name__ == "__main__":
    finish_split(sys.argv[1])
