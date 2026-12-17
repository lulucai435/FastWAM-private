"""CPU checks for exact ACS reproduction and controlled schedule interventions."""
import itertools
import unittest

import numpy as np

from schedules import (build_bank, optimal_updates, quotas, schedule_score,
                       validate_mask)


class ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = build_bank()
        cls.arms = {row["name"]: row for row in cls.bank["arms"]}

    def mask(self, name):
        return np.asarray(self.arms[name]["mask"], dtype=bool)

    def test_segmentation_matches_bruteforce_and_ties(self):
        rng = np.random.default_rng(8217)
        for sim in (rng.uniform(-1, 1, size=(6, 6)), np.ones((6, 6))):
            for count in (1, 2, 3, 6):
                candidates = [(schedule_score(sim, [0, *suffix]), (0, *suffix))
                              for suffix in itertools.combinations(range(1, 6), count - 1)]
                expected = min(candidates, key=lambda value: (-value[0], value[1]))
                updates, score = optimal_updates(sim, count)
                self.assertEqual(tuple(updates), expected[1])
                self.assertAlmostEqual(score, expected[0])

    def test_all_masks_have_prefix_nonempty_steps_and_exact_cost(self):
        self.assertEqual(len(self.arms), 28)
        for name, arm in self.arms.items():
            with self.subTest(name=name):
                validate_mask(self.mask(name), arm["calls"])
                self.assertEqual(sum(arm["calls_per_step"]), arm["calls"])
                self.assertEqual(sum(arm["updates_per_layer"]), arm["calls"])
        self.assertEqual(self.arms["full"]["calls"], 300)

    def test_original_global_anchors_and_calibration_provenance(self):
        self.assertTrue(self.arms["global50"]["reproduces_legacy"])
        self.assertTrue(self.arms["global60"]["reproduces_legacy"])
        self.assertEqual(self.arms["global50"]["calls"], 165)
        self.assertEqual(self.arms["global60"]["calls"], 138)
        self.assertEqual(self.bank["provenance"]["global50_to_global60"],
                         dict(removed_updates=59, added_updates=32, net_removed_calls=27))
        self.assertTrue(self.bank["provenance"]["calibration_mean_reconstructed"])
        self.assertEqual(len(self.bank["provenance"]["calibration_ids"]), 36)

    def test_nested_path_only_deletes_and_matches_acs_total_calls(self):
        previous = self.mask("global50")
        for budget, cost in ((52, 160), (54, 154), (56, 149), (58, 143), (60, 138)):
            current = self.mask(f"nested{budget}")
            self.assertFalse(np.any(previous & ~current))
            self.assertEqual(self.arms[f"nested{budget}"]["calls"], cost)
            self.assertEqual(self.arms[f"global{budget}"]["calls"], cost)
            self.assertEqual(int(quotas(budget).sum()), cost)
            previous = current

    def test_restore_changes_exactly_k_g50_only_positions(self):
        g50, g60 = self.mask("global50"), self.mask("global60")
        missing = g60 & ~g50
        for count in (1, 3, 5, 10):
            current = self.mask(f"restore{count}")
            changes = g60 & ~current
            self.assertEqual(int(changes.sum()), count)
            self.assertFalse(np.any(changes & ~missing))
            self.assertFalse(np.any(~g60 & current))
            self.assertEqual(self.arms[f"restore{count}"]["calls"], 138 + count)

    def test_exchange_changes_exactly_k_pairs_and_keeps_calls(self):
        g50, g60 = self.mask("global50"), self.mask("global60")
        for count in (1, 3, 5, 10):
            current = self.mask(f"exchange{count}")
            additions, removals = g60 & ~current, ~g60 & current
            self.assertEqual(int(additions.sum()), count)
            self.assertEqual(int(removals.sum()), count)
            self.assertFalse(np.any(additions & g50))
            self.assertFalse(np.any(removals & ~g50))
            self.assertEqual(self.arms[f"exchange{count}"]["calls"], 138)

    def test_step_restoration_is_local_and_complete(self):
        g50, g60 = self.mask("global50"), self.mask("global60")
        total = 0
        for arm in self.bank["arms"]:
            if arm["family"] != "restore_step":
                continue
            step = arm["step_index"]
            expected = g60.copy()
            expected[step] &= g50[step]
            np.testing.assert_array_equal(self.mask(arm["name"]), expected)
            total += arm["restored_calls"]
        self.assertEqual(total, 59)

    def test_repeated_construction_is_identical(self):
        self.assertEqual(self.bank, build_bank())


if __name__ == "__main__":
    unittest.main(verbosity=2)
