"""Implement the controller interface used by the frozen RoboTwin evaluation adapter."""
from functools import lru_cache
from itertools import groupby
import random

from common import BANK_FILE, ROOT, outdir, read, sha
from skill_labels import SkillTracker


@lru_cache(None)
def state_stats():
    file = ROOT.parents[1] / "data/robotwin_h64_assets/release/robotwin_uncond_3cam_384_dataset_stats.json"
    return read(file)["state"]["default"]


def shuffle_windows(budgets, pair_hash):
    """Keep the first plan at 68 and preserve each non-baseline window, including its doses."""
    assert budgets and budgets[0] == 68
    windows = [list(group) for active, group in groupby(budgets[1:], lambda b: b != 68) if active]
    if not windows:
        return list(budgets)
    rng = random.Random("skill-budget-v1/" + pair_hash)
    rng.shuffle(windows)
    free = budgets.count(68) - 1 - (len(windows) - 1)
    bars = sorted(rng.sample(range(free + len(windows)), len(windows)))
    out, prev = [68], -1
    for i, (bar, window) in enumerate(zip(bars, windows)):
        out.extend([68] * (bar - prev - 1 + int(i > 0)))
        out.extend(window)
        prev = bar
    out.extend([68] * (len(budgets) - len(out)))
    assert sorted(out) == sorted(budgets)
    return out


class Controller:
    def __init__(self, arm, task, scene, pair_hash):
        self.arm = arm
        self.tracker = SkillTracker(task)
        self.policy = read(BANK_FILE)["by_skill"]
        self.reference = None
        self.high_count = 0
        if arm == "random":
            path = outdir("skill", task) / "episodes" / f"{scene:04d}.json"
            episode = read(path)
            assert episode["pair_sha256"] == pair_hash and episode["schedules_sha256"] == sha(BANK_FILE)
            self.sequence = shuffle_windows([p["budget"] for p in episode["plans"]], pair_hash)
            self.reference = dict(path=str(path), sha256=sha(path), reference_budgets=self.sequence)
        else:
            assert arm == "skill"
            state_stats()

    def decode_opening(self, normalized):
        # The shared adapter passes this return value unchanged into decide().
        assert len(normalized) == 14
        s = state_stats()
        return [v*(scale+1e-8)+mean for v, scale, mean in zip(normalized, s["global_std"], s["global_mean"])]

    def decide(self, index, raw_state=None, previous_tail=None):
        if self.arm == "skill":
            label = self.tracker.observe(raw_state)
            budget = self.policy[label]
        else:
            label = None
            budget = self.sequence[index] if index < len(self.sequence) else 68
        decision = dict(arm=self.arm, plan_index=index, skill=label, budget=budget,
                        raw_state=raw_state, high_count_before=self.high_count)
        self.high_count += int(budget == 150)
        return decision
