"""Mechanism tests: global constraints, objective correctness, and exact tiny oracle."""
import importlib.util
import itertools
from pathlib import Path
import unittest

import numpy as np

from schedule_solver import enumerate_patterns, mask_score, solve_schedule


def brute_force(sim, calls, counts=None, weights=None, prefix_layers=0, terminal_anchor=False, coverage=True):
    layers, steps, _ = sim.shape
    banks = []
    for layer in range(layers):
        mandatory = {0} | ({1} if layer < prefix_layers else set()) | ({steps - 1} if terminal_anchor else set())
        banks.append(enumerate_patterns(sim[layer], mandatory, None if counts is None else counts[layer], weights))
    candidates = []
    for selected in itertools.product(*banks):
        if sum(p.count for p in selected) != calls:
            continue
        if coverage and set().union(*(set(p.updates) for p in selected)) != set(range(steps)):
            continue
        candidates.append(sum(p.score for p in selected))
    return max(candidates) if candidates else None


class JointScheduleTests(unittest.TestCase):
    def test_free_and_fixed_match_exhaustive_global_oracle(self):
        rng = np.random.default_rng(20261101)
        sim = rng.uniform(-1, 1, size=(3, 4, 4))
        for weights in (None, np.array([1., 2., 4., 8.])):
            for counts, calls in ((None, 8), ([3, 3, 2], 8)):
                for anchor in (False, True):
                    with self.subTest(weights=weights, counts=counts, anchor=anchor):
                        result = solve_schedule(sim, calls, layer_counts=counts, step_weights=weights,
                            prefix_layers=1, terminal_anchor=anchor)
                        expected = brute_force(sim, calls, counts, weights, 1, anchor)
                        self.assertAlmostEqual(result['weighted_score'], expected, places=11)
                        self.assertTrue(result['optimal_within_solver_tolerances'])
                        self.assertLessEqual(result['proxy_absolute_gap'], 1e-9)

    def test_coverage_changes_solution_and_matches_joint_oracle(self):
        sim = np.ones((2, 4, 4))
        # Both layers independently spend their second update at step1; enforcing
        # full coverage requires a different allocation, unlike a greedy repair.
        sim[:, 0, 1:] = 0.
        result = solve_schedule(sim, 5, prefix_layers=0)
        self.assertAlmostEqual(result['weighted_score'], brute_force(sim, 5), places=11)
        self.assertTrue(np.all(np.asarray(result['calls_per_step']) >= 1))
        no_coverage = solve_schedule(sim, 5, prefix_layers=0, require_step_coverage=False)
        self.assertGreaterEqual(no_coverage['weighted_score'], result['weighted_score'])

    def test_weighting_uses_target_axis_and_normalization(self):
        sim = np.array([[[1., .2, .3], [.9, 1., .7], [.8, .6, 1.]]])
        mask = np.array([[False], [True], [False]])
        expected = (1 * 1 + .2 * 2 + 1 * 3) / 2
        self.assertAlmostEqual(mask_score(sim, mask, [1, 2, 3]), expected)
        self.assertEqual(mask_score(sim, mask, [1, 2, 3]), mask_score(sim, mask, [10, 20, 30]))

    def test_fixed_without_coverage_matches_original_layer_dp(self):
        path = Path(__file__).resolve().parents[1] / 'cache_cliff_20261029_v1/schedules.py'
        spec = importlib.util.spec_from_file_location('frozen_cliff_schedules', path)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        sim = np.random.default_rng(82).uniform(-1, 1, size=(4, 6, 6))
        counts = [3, 4, 2, 5]
        expected = []
        for layer, count in enumerate(counts):
            if layer < 2:
                tail, _ = old.optimal_updates(sim[layer, 1:, 1:], count - 1)
                updates = [0] + [t + 1 for t in tail]
            else:
                updates, _ = old.optimal_updates(sim[layer], count)
            expected.append(old.schedule_score(sim[layer], updates))
        result = solve_schedule(sim, sum(counts), layer_counts=counts, prefix_layers=2,
                                require_step_coverage=False)
        self.assertAlmostEqual(result['weighted_score'], sum(expected), places=11)

    def test_same_build_repeats_identically_even_when_tied(self):
        sim = np.ones((3, 4, 4))
        first = solve_schedule(sim, 7, prefix_layers=1)
        second = solve_schedule(sim, 7, prefix_layers=1)
        self.assertEqual(first['mask'], second['mask'])
        self.assertEqual(first['weighted_score'], 12.)

    def test_invalid_counts_and_infeasible_coverage_do_not_return_masks(self):
        sim = np.ones((2, 4, 4))
        with self.assertRaises(ValueError):
            solve_schedule(sim, 5, layer_counts=[2, 2], prefix_layers=0)
        with self.assertRaises(ValueError):
            solve_schedule(sim, 5, step_weights=[1, 0, 1, 1], prefix_layers=0)
        result = solve_schedule(sim, 2, prefix_layers=0, require_optimal=False)
        self.assertEqual(result['status'], 2)
        self.assertIsNone(result['mask'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
