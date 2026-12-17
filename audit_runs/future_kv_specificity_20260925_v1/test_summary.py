import unittest

import numpy as np

from common import PREVIOUS, module
from summarize import distribution


class SummaryTests(unittest.TestCase):
    def test_assignment_metrics_are_averaged_not_scores(self):
        result = distribution([.2, .6, .7])
        self.assertAlmostEqual(result['mean'], .5)
        self.assertAlmostEqual(result['std'], np.std([.2, .6, .7], ddof=1))
        self.assertEqual(result['defined'], 3)

    def test_undefined_preserved(self):
        result = distribution([None] * 64)
        self.assertIsNone(result['mean'])
        self.assertIsNone(result['std'])
        self.assertEqual(result['defined'], 0)

    def test_donor_target_axis_and_noise_mean(self):
        pairwise = np.arange(5 * 4 * 5).reshape(5, 4, 5)
        donors = np.array([2, 4, 1, 0, 3])
        scores = pairwise[donors, :, np.arange(5)].mean(axis=1)
        for i in range(5):
            self.assertEqual(scores[i], np.mean([pairwise[donors[i], s, i] for s in range(4)]))

    def test_ties_both_classes_and_strict_threshold(self):
        stats = module('test_fixed_stats', PREVIOUS / 'frozen_v2/analysis.py')
        independent = module('test_independent_stats', PREVIOUS / 'recheck.py')
        score = np.array([1., 2., 2., 1., 3., 3.])
        k4 = np.array([.09, .1, .11, .03, .2, .1])
        full = k4 * 2
        tasks = np.array(['a'] * 3 + ['b'] * 3)
        result = stats.describe(score, k4, full, tasks)
        reference = independent.metrics(score, k4, full, tasks)
        self.assertEqual(result['reliable'], 2)
        self.assertEqual(result['stale'], 4)
        for field, value in reference.items():
            independent.close(value, result[field])

    def test_single_class_metrics_are_na(self):
        stats = module('test_single_class', PREVIOUS / 'frozen_v2/analysis.py')
        result = stats.describe([1, 2, 3], [.01, .02, .03], [.02, .03, .04], ['a'] * 3)
        for field in ('reliable_auroc', 'reliable_ap', 'stale_auroc', 'stale_ap'):
            self.assertIsNone(result[field])


if __name__ == '__main__':
    unittest.main()
