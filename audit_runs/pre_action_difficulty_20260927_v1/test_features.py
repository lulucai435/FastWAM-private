import unittest
import numpy as np
from feature_defs import current_features, old_tail_controls


class FeatureTests(unittest.TestCase):
    def test_direct_pairwise_and_spectral_reference(self):
        h = np.random.default_rng(42).normal(size=(12, 9))
        values, flags = current_features(h)
        norms = np.sqrt(np.square(h).sum(axis=1))
        pairwise = [1-h[i]@h[j]/(norms[i]*norms[j]) for i in range(len(h)) for j in range(len(h)) if i != j]
        eigen = np.linalg.eigvalsh((h-h.mean(0)) @ (h-h.mean(0)).T)
        expected = [np.std(h, axis=0).mean(), np.mean(pairwise), norms.mean(), norms.std(),
                    norms.std()/norms.mean(), eigen.sum()**2/np.square(eigen).sum()]
        np.testing.assert_allclose(values, expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(flags, dict(zero_tokens=0, zero_centered_energy=False))

    def test_constant_and_zero_limits(self):
        ones, flags = current_features(np.ones((4, 3)))
        np.testing.assert_allclose(ones, [0, 0, np.sqrt(3), 0, 0, 0], atol=1e-12)
        self.assertTrue(flags['zero_centered_energy'])
        zeros, flags = current_features(np.zeros((4, 3)))
        np.testing.assert_array_equal(zeros, [0, 1, 0, 0, 0, 0])
        self.assertEqual(flags['zero_tokens'], 4)

    def test_permutation_and_scale(self):
        h = np.random.default_rng(7).normal(size=(10, 5))
        a, _ = current_features(h)
        b, _ = current_features(h[::-1])
        c, _ = current_features(h*3)
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(c[[1, 4, 5]], a[[1, 4, 5]], rtol=1e-12)
        np.testing.assert_allclose(c[[0, 2, 3]], a[[0, 2, 3]]*3, rtol=1e-12)

    def test_controls(self):
        tail = np.arange(16)[:, None]*np.ones((1, 7))
        np.testing.assert_allclose(old_tail_controls(tail), [np.sqrt(7), 0])
        np.testing.assert_array_equal(old_tail_controls(np.ones((16, 7))), [0, 0])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            current_features(np.ones((1, 7)))
        with self.assertRaises(ValueError):
            current_features(np.full((2, 7), np.nan))
        with self.assertRaises(ValueError):
            old_tail_controls(np.zeros((32, 7)))


if __name__ == '__main__':
    unittest.main()
