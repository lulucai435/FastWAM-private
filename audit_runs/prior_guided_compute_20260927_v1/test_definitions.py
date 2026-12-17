import unittest

import numpy as np

from definitions import prior_initialization, action_errors, oracle_labels, signal_bins, nonmonotonicity


class DefinitionTests(unittest.TestCase):
    def test_all_n_masked_initialization(self):
        p = np.arange(224, dtype=np.float32).reshape(32, 7)
        noise = np.random.default_rng(42).normal(size=(32, 7)).astype(np.float32)
        for n in range(1, 11):
            x = prior_initialization(p, noise, n)
            np.testing.assert_array_equal(x[16:], noise[16:])
            np.testing.assert_array_equal(x[:16], (1 - n / 10.) * p[16:] + (n / 10.) * noise[:16])
        np.testing.assert_array_equal(prior_initialization(p, noise, 10), noise)

    def test_first_hit_is_not_conservative(self):
        e = np.array([[.03, .004, .018, .003, .002, .015, .001, .004, .005, 0]])
        conservative, first_hit = oracle_labels(e, .01)
        self.assertEqual(conservative.tolist(), [7])
        self.assertEqual(first_hit.tolist(), [2])

    def test_strict_threshold_and_fallback(self):
        e = np.full((2, 10), .01)
        e[:, -1] = 0
        e[1, :] = 0
        n, _ = oracle_labels(e, .01)
        self.assertEqual(n.tolist(), [10, 1])

    def test_reference_and_overlap_only(self):
        actions = np.zeros((10, 32, 7), dtype=np.float32)
        actions[:9, :16] = .125
        actions[:9, 16:] = 1000
        np.testing.assert_array_equal(action_errors(actions), [.125] * 9 + [0])

    def test_bins_do_not_split_ties(self):
        edges, bins = signal_bins(np.ones(30))
        self.assertEqual(len(edges), 4)
        self.assertEqual(len(set(bins)), 1)

    def test_nonmonotonicity_counts(self):
        errors = np.array([[.02, .01, .015, .012, .011, .01, .009, .008, .005, 0],
                           [.09, .08, .07, .06, .05, .04, .03, .02, .01, 0]])
        result = nonmonotonicity(errors)
        self.assertEqual(result['strict']['curves'], 1)
        self.assertEqual(result['strict']['adjacent_increases'], 1)
        self.assertEqual(result['strict']['fraction'], .5)
        self.assertAlmostEqual(result['max_upward_jump']['maximum'], .005)

    def test_oracle_against_nested_loops(self):
        errors = np.random.default_rng(102).uniform(0, .05, size=(100, 10))
        errors[:, -1] = 0
        for delta in (.005, .01, .02, .04):
            actual, _ = oracle_labels(errors, delta)
            expected = [next(n for n in range(1, 11) if all(v < delta for v in row[n-1:])) for row in errors]
            np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
