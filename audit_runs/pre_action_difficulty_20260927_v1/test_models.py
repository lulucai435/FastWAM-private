import unittest
import numpy as np
from models import ridge_predict, task_oof, nested_select


class ModelTests(unittest.TestCase):
    def test_against_augmented_least_squares(self):
        rng = np.random.default_rng(4)
        x, y, test = rng.normal(size=(40, 2)), rng.normal(size=40), rng.normal(size=(7, 2))
        pred, fit = ridge_predict(x, y, test)
        z = (x-x.mean(0))/x.std(0)
        coef = np.linalg.lstsq(np.vstack([z, np.eye(2)]),
                               np.concatenate([y-y.mean(), np.zeros(2)]), rcond=None)[0]
        expected = y.mean() + ((test-x.mean(0))/x.std(0))@coef
        np.testing.assert_allclose(pred, expected, atol=1e-12)
        np.testing.assert_array_equal(fit['mean'], x.mean(0))

    def test_constant_feature(self):
        pred, fit = ridge_predict(np.ones((5, 1)), np.arange(5), np.ones((2, 1)))
        np.testing.assert_array_equal(pred, [2, 2])
        self.assertEqual(fit['scale'], [1.])

    def test_no_outer_label_leakage_in_selection_or_prediction(self):
        rng = np.random.default_rng(11)
        tasks = np.repeat(['a', 'b', 'c', 'd'], 8)
        s, candidates = rng.normal(size=32), rng.normal(size=(32, 3))
        y = 4+s+candidates[:, 1]+rng.normal(size=32)*.1
        prediction, folds = nested_select(s, candidates, y, tasks)
        altered = y.copy()
        altered[tasks == 'a'] += 1000
        changed_prediction, changed_folds = nested_select(s, candidates, altered, tasks)
        np.testing.assert_array_equal(prediction[tasks == 'a'], changed_prediction[tasks == 'a'])
        self.assertEqual(folds[0], changed_folds[0])
        for fold in folds:
            self.assertNotIn(fold['test_task'], fold['train_tasks'])
            self.assertEqual(fold['inner_task_count'], 3)

    def test_oof_covers_every_row_once(self):
        x = np.arange(24).reshape(12, 2)
        y = np.arange(12)
        tasks = np.repeat(['a', 'b', 'c'], 4)
        prediction, folds = task_oof(x, y, tasks)
        self.assertEqual(sorted(sum([f['test_indices'] for f in folds], [])), list(range(12)))
        self.assertTrue(np.isfinite(prediction).all())


if __name__ == '__main__':
    unittest.main()
