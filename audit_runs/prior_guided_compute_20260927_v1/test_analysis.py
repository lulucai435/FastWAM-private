import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from analyze_compute import correlation, describe, summarize, render, write_outputs


def fixture(labels, signals, tasks):
    entries = [dict(key=['synthetic_suite', t, 0, i], signal=float(s))
               for i, (s, t) in enumerate(zip(signals, tasks))]
    errors = np.zeros((len(labels), 10))
    for i, n in enumerate(labels):
        errors[i, :n-1] = .03
    return entries, errors


class AnalysisTests(unittest.TestCase):
    def test_pooled_and_task_demeaned_distinct(self):
        result = describe([1., 2., 3., 11., 12., 13.], [3, 2, 1, 10, 9, 8],
                          ['a', 'a', 'a', 'b', 'b', 'b'])
        self.assertGreater(result['rho'], 0)
        self.assertAlmostEqual(result['task_demeaned_rho'], -1.)
        self.assertAlmostEqual(result['mean_nstar'], 5.5)
        self.assertAlmostEqual(result['theoretical_action_nfe_reduction'], .45)

    def test_tied_ranks_and_undefined(self):
        self.assertAlmostEqual(correlation([1., 1., 2., 3.], [2, 2, 3, 4])['rho'], 1.)
        self.assertIsNone(correlation([1., 2., 3.], [10, 10, 10])['rho'])
        self.assertEqual(correlation([1., 2.], [1, 2])['reason'], 'fewer_than_3')

    def test_all_labels_ten(self):
        entries, errors = fixture([10] * 12, np.arange(12), [0] * 6 + [1] * 6)
        result = summarize(entries, errors)
        primary = result['thresholds'][0]
        self.assertEqual(primary['delta'], .01)
        self.assertEqual(primary['distribution_n1_to_n10'], [0] * 9 + [12])
        self.assertEqual(primary['theoretical_action_nfe_reduction'], 0.)
        self.assertEqual(primary['signs']['undefined'], 2)
        self.assertIsNone(primary['rho'])
        self.assertIsNone(primary['task_demeaned_rho'])
        self.assertEqual(len(primary['task_bins']), 10)

    def test_same_signal_range_different_tasks(self):
        entries, errors = fixture([2] * 6 + [8] * 6, np.ones(12), [0] * 6 + [1] * 6)
        result = summarize(entries, errors)
        primary = result['thresholds'][0]
        self.assertEqual([r['states'] for r in primary['bins']], [0, 0, 0, 0, 12])
        comparison = primary['same_bin_task_comparison'][4]
        self.assertEqual(comparison['eligible_tasks'], 2)
        self.assertEqual(comparison['task_mean_spread'], 6.)
        self.assertEqual(comparison['task_median_spread'], 6.)
        self.assertIsNone(primary['rho'])
        json.dumps(result, allow_nan=False)

    def test_first_hit_gap_and_secondary_thresholds(self):
        entries, errors = fixture([3] * 4, [1., 2., 3., 4.], [0] * 4)
        errors[0] = [.003, .02, .003, .003, .03, .003, .003, .003, .003, 0]
        result = summarize(entries, errors)
        self.assertEqual([r['delta'] for r in result['thresholds']], [.01, .005, .02, .04])
        self.assertEqual(result['thresholds'][0]['nstar'][0], 6)
        self.assertEqual(result['thresholds'][0]['naive_first_hit'][0], 1)
        self.assertEqual(result['thresholds'][0]['conservative_vs_first_hit']['max_extra_steps'], 5)
        self.assertEqual(result['nonmonotonicity']['strict']['adjacent_increases'], 2)
        self.assertTrue(all(n == 1 for n in result['thresholds'][3]['nstar']))

    def test_frozen_bins_and_duplicate_states(self):
        entries, errors = fixture([4] * 5, np.arange(5), [0] * 5)
        with self.assertRaises(AssertionError):
            summarize(entries, errors, frozen_edges=[0, 0, 0, 0])
        entries[1]['key'] = entries[0]['key']
        with self.assertRaises(ValueError):
            summarize(entries, errors)

    def test_export_is_draft_and_contains_all_errors(self):
        entries, errors = fixture([1, 2, 3, 4, 5, 6], np.arange(6), [0] * 3 + [1] * 3)
        result = summarize(entries, errors)
        with tempfile.TemporaryDirectory(prefix='synthetic-prior-stats-') as root:
            output = Path(root) / 'synthetic-only'
            write_outputs(output, entries, errors, result, 'SYNTHETIC TEST ONLY; no sampler run')
            self.assertEqual(json.loads((output / 'SUMMARY.json').read_text()), result)
            report = (output / 'RESULTS_DRAFT.md').read_text()
            self.assertIn('PENDING SCIENTIFIC REVIEW', report)
            self.assertIn('SYNTHETIC TEST ONLY', report)
            self.assertIn('Task dependence within the same signal ranges', report)
            self.assertIn('e_N10', (output / 'error_curves.csv').read_text().splitlines()[0])
            self.assertEqual(len((output / 'error_curves.csv').read_text().splitlines()), 7)
            self.assertEqual(len((output / 'task_bins.csv').read_text().splitlines()), 4 * 5 * 2 + 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
