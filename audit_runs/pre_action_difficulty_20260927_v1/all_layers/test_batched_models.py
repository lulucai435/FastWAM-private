import unittest
import numpy as np
from batched_models import batched_sc_predict, nested_select
from models import ridge_predict, nested_select as scalar_nested


class BatchedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(723)
        self.s = rng.normal(size=80)
        self.c = rng.normal(size=(80, 7))
        self.c[:, 2] = 5.
        self.c[:, 3] = self.s
        self.c[:, 4] = self.c[:, 0]
        self.y = 4 + .7*self.s + self.c[:, 6] + .3*rng.normal(size=80)
        self.tasks = np.repeat(['a','b','c','d','e'], 16)

    def test_against_scalar_ridge_with_constants_and_collinearity(self):
        for s in [self.s, np.ones(80)]:
            actual = batched_sc_predict(s[:60], self.c[:60], self.y[:60], s[60:], self.c[60:])
            for i in range(7):
                x = np.column_stack([s, self.c[:, i]])
                expected, _ = ridge_predict(x[:60], self.y[:60], x[60:])
                np.testing.assert_allclose(actual[:,i], expected, atol=1e-12, rtol=1e-12)

    def test_nested_matches_scalar_all_scores_and_selected_predictions(self):
        actual, folds = nested_select(self.s, self.c, self.y, self.tasks)
        expected, reference = scalar_nested(self.s, self.c, self.y, self.tasks)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
        for a, b in zip(folds, reference):
            np.testing.assert_allclose(a['inner_macro_mae'], b['inner_macro_mae'], atol=1e-12, rtol=1e-12)
            self.assertEqual(a['selected_index'], b['selected_index'])

    def test_outer_labels_cannot_affect_own_selection_or_predictions(self):
        before, folds = nested_select(self.s, self.c, self.y, self.tasks)
        altered = self.y.copy()
        altered[self.tasks == 'a'] += 10000
        after, changed = nested_select(self.s, self.c, altered, self.tasks)
        np.testing.assert_array_equal(before[self.tasks == 'a'], after[self.tasks == 'a'])
        self.assertEqual(folds[0], changed[0])

    def test_exact_ties_use_first_candidate(self):
        c = np.tile(self.c[:, 6:7], (1,3))
        _, folds = nested_select(self.s, c, self.y, self.tasks)
        self.assertTrue(all(f['selected_index'] == 0 for f in folds))


if __name__ == '__main__':
    unittest.main()
