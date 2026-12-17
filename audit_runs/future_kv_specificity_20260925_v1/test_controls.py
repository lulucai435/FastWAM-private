import unittest

import numpy as np

from common import direct_distance, pair_distances, wrong_donors


class ControlsTests(unittest.TestCase):
    def test_distance_orientation(self):
        a = np.array([[1., 2.], [3., 5.]])
        b = np.array([[7., 8.], [9., 10.], [5., 1.]])
        result = pair_distances(a, b)
        for i in range(2):
            for j in range(3):
                self.assertAlmostEqual(result[i, j], direct_distance(a[i], b[j]), places=13)
        self.assertNotEqual(direct_distance(a[0], b[0]), direct_distance(b[0], a[0]))

    def test_zero_denominator(self):
        self.assertEqual(pair_distances([[1., 0]], [[0., 0]])[0, 0], 1e12)
        self.assertEqual(pair_distances([[0., 0]], [[0., 0]])[0, 0], 0)

    def test_invalid_distance(self):
        for a, b in [([[np.nan]], [[1]]), ([[1, 2]], [[1]])]:
            with self.assertRaises(ValueError):
                pair_distances(a, b)

    def test_cross_episode_even_with_imbalanced_lengths(self):
        tasks = np.array(['a'] * 12 + ['b'] * 4)
        eps = np.array([0] * 10 + [1, 2] + [0, 0, 1, 2])
        for seed in range(64):
            donors = wrong_donors(tasks, eps, seed)
            self.assertTrue(np.all(tasks[donors] == tasks))
            self.assertTrue(np.all(eps[donors] != eps))
            self.assertTrue(np.all(donors != np.arange(len(tasks))))
            np.testing.assert_array_equal(donors, wrong_donors(tasks, eps, seed))

    def test_no_eligible_donor_fails(self):
        with self.assertRaises(ValueError):
            wrong_donors(['a', 'b'], [0, 1], 42)


if __name__ == '__main__':
    unittest.main()
