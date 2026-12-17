"""CPU checks of fold preprocessing, the PCA factorization and classifier fit."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from fit_classifier import (fit_pca, transform_pca, fit_scaler, transform_scaler,
                            fit_logistic, predict_logistic, normalize_world,
                            one_hot, load_dataset, metrics, fit_all, predict_saved_model)


class PreprocessingTests(unittest.TestCase):
    def test_gram_pca_matches_training_svd_projection(self):
        rng = np.random.default_rng(4)
        train = rng.normal(size=(12, 25))
        train[:, 2] = 7.
        state = fit_pca(train, 5)
        z = transform_scaler(train, state['scaler'])
        _, singular, vt = np.linalg.svd(z, full_matrices=False)
        self.assertEqual(state['components'].shape, (5, 24))
        np.testing.assert_allclose(state['singular_values'], singular[:5], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(state['components'].T @ state['components'], vt[:5].T @ vt[:5], atol=1e-9)
        train_score = transform_pca(train, state)
        np.testing.assert_allclose(train_score.mean(0), 0., atol=1e-12)
        np.testing.assert_allclose(train_score.std(0), 1., atol=1e-12)

    def test_test_values_cannot_modify_training_transform(self):
        rng = np.random.default_rng(7)
        train = rng.normal(size=(9, 16))
        state = fit_pca(train)
        before = [state['scaler']['mean'].copy(), state['scaler']['std'].copy(), state['components'].copy()]
        first = transform_pca(np.ones((1, 16)), state)
        huge = transform_pca(np.full((1, 16), 1e6), state)
        self.assertEqual(first.shape, (1, 8))
        self.assertTrue(np.isfinite(huge).all())
        for old, current in zip(before, (state['scaler']['mean'], state['scaler']['std'], state['components'])):
            np.testing.assert_array_equal(old, current)

    def test_degenerate_training_features_and_unseen_task(self):
        train = np.ones((5, 8))
        pca = fit_pca(train)
        self.assertEqual(transform_pca(np.ones((2, 8)), pca).shape, (2, 0))
        np.testing.assert_array_equal(one_hot(['new', 'a'], ['a', 'b']), [[0., 0.], [1., 0.]])

    def test_world_normalization_equalizes_layer_camera_magnitude(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(4, 3, 3, 7))
        factors = rng.uniform(.1, 10., size=(4, 3, 3, 1))
        np.testing.assert_allclose(normalize_world(x), normalize_world(x*factors), atol=1e-12)
        normalized = normalize_world(x).reshape(4, 3, 3, 7)
        np.testing.assert_allclose(np.linalg.norm(normalized, axis=-1), 1.)


class LogisticTests(unittest.TestCase):
    def test_balanced_small_fit_converges_and_preserves_expected_order(self):
        x = np.array([[-3.], [-2.], [-1.], [1.], [2.], [3.]])
        y = np.array([0, 0, 0, 1, 1, 1])
        state = fit_logistic(x, y)
        score = predict_logistic(x, state)
        self.assertTrue(state['converged'])
        self.assertLess(state['gradient_max_abs'], 1e-5)
        self.assertTrue(np.all(np.diff(score) > 0))
        np.testing.assert_array_equal(score >= .5, y)

    def test_single_class_fallback_is_explicit(self):
        state = fit_logistic(np.ones((3, 2)), np.zeros(3, dtype=int))
        self.assertTrue(state['single_class'])
        np.testing.assert_array_equal(predict_logistic(np.ones((2, 2)), state), [0., 0.])

    def test_metrics_count_false_upgrades_without_claiming_harm(self):
        result = metrics(np.array([1, 1, 0, 0]), np.array([.9, .2, .8, .1]))
        self.assertEqual(result['rescue_selected'], 1)
        self.assertEqual(result['low97_sufficient_selected_for_upgrade'], 1)
        self.assertNotIn('policy_sr', result)


class DatasetTests(unittest.TestCase):
    def test_missing_features_do_not_train_partial_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [dict(state_id='one', scene_key='t:one', task='t', label=0),
                    dict(state_id='two', scene_key='t:two', task='t', label=1)]
            (root / 'CASES.json').write_text(json.dumps(dict(rows=rows)))
            data = load_dataset(root)
            self.assertEqual(data['status'], 'incomplete')
            self.assertEqual(len(data['missing']), 2)
            self.assertFalse(data['training_started'])

    def test_saved_models_reproduce_predictions_and_keep_unknown_out_of_training(self):
        rng = np.random.default_rng(77)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [dict(state_id=f's{i}', scene_key=f't:{i}', task='a' if i < 4 else 'b',
                         label=(i % 2 if i < 8 else None)) for i in range(9)]
            dataset = dict(rows=rows, labels=np.array([r['label'] if r['label'] is not None else -1 for r in rows]),
                           world=rng.normal(size=(9, 3, 3, 17)), proprio=rng.normal(size=(9, 14)))
            predictions = fit_all(dataset, root)
            meta = json.loads((root / 'MODELS.json').read_text())
            self.assertEqual(len(meta['training_scene_keys']), 8)
            self.assertNotIn('t:8', meta['training_scene_keys'])
            for family in ('task_only', 'proprio_only', 'world_only', 'world_proprio'):
                expected = [r['score'] for r in predictions if r['family'] == family]
                actual = predict_saved_model(root / 'MODEL_PARAMETERS.npz', dataset['world'], dataset['proprio'],
                                             [r['task'] for r in rows], family)
                np.testing.assert_allclose(actual, expected, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
