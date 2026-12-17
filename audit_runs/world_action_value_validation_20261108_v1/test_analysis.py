"""Leakage, signed-target and allocation checks on synthetic CPU data only."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import analysis as a


def fixture(tasks=4):
    rng = np.random.default_rng(73)
    rows = []
    for split, episodes in [('train', (0, 1)), ('validation', (2,))]:
        for task in range(tasks):
            for episode in episodes:
                for frame in range(2):
                    rows.append(dict(state_id=f'{split}:{task}:{episode}:{frame}', split=split,
                                     task_name=f'task{task}', episode_index=episode, frame_index=frame))
    n = len(rows)
    latent = np.linspace(.1, 2., n)
    rng.shuffle(latent)
    denominator = rng.uniform(.2, 2., n)
    data = dict(input=rng.normal(size=(n, 14)), prefix=rng.normal(size=(n, 19)),
        motion=rng.normal(size=(n, 8)), interaction_raw=np.c_[latent * denominator, denominator],
        world_raw=np.c_[rng.uniform(.1, 2., n), np.ones(n)],
        residual_raw=np.c_[rng.uniform(.1, 2., n), denominator])
    gain = .02 * (latent - 1.)
    data['errors_rmse8'] = np.c_[np.full(n, .05), .05 - gain]
    data['errors_rmse32'] = data['errors_rmse8'] * .9
    return data, rows


class AnalysisTests(unittest.TestCase):
    def test_test_rows_rejected_before_npz_open_and_episode_overlap_rejected(self):
        data, rows = fixture()
        bad = copy.deepcopy(rows)
        bad[-1]['split'] = 'test'
        with self.assertRaisesRegex(ValueError, 'no test access'):
            a.validate(data, bad)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'DATASET.json').write_text(json.dumps(dict(rows=bad)))
            # The archive does not exist: split rejection must happen first.
            with self.assertRaisesRegex(ValueError, 'Refusing to open'):
                a.analyze_dataset(root, root / 'output')
        bad = copy.deepcopy(rows)
        bad[-1]['episode_index'] = 0
        with self.assertRaisesRegex(ValueError, 'Episode leakage'):
            a.validate(data, bad)

    def test_fold_floor_and_standardizer_only_use_training_indices(self):
        data, rows = fixture()
        train, val, _ = a.validate(data, rows)
        gain = data['errors_rmse8'][:, 0] - data['errors_rmse8'][:, 1]
        original = a.fit_candidates(data, gain, train, 'plus_interaction', (.1,))[.1]
        changed = {k: v.copy() for k, v in data.items()}
        changed['interaction_raw'][val] = [1e15, 1e10]
        changed['input'][val] = -1e8
        gain[val] += 1e5
        another = a.fit_candidates(changed, gain, train, 'plus_interaction', (.1,))[.1]
        self.assertEqual(original, another)
        self.assertAlmostEqual(original['preprocessing']['denominator_floors']['interaction_raw'],
                               max(1e-8, .01 * np.median(data['interaction_raw'][train, 1])))

    def test_nested_oof_predictions_and_threshold_ignore_held_task_labels(self):
        data, rows = fixture()
        train, _, groups = a.validate(data, rows)
        gain = data['errors_rmse8'][:, 0] - data['errors_rmse8'][:, 1]
        p, c, folds = a.nested_oof(data, gain, groups, train, 'plus_interaction', (.1, 1.))
        changed = gain.copy()
        changed[groups == 'task0'] = 1e6
        p2, c2, folds2 = a.nested_oof(data, changed, groups, train, 'plus_interaction', (.1, 1.))
        held = groups[train] == 'task0'
        np.testing.assert_array_equal(p[held], p2[held])
        np.testing.assert_array_equal(c[held], c2[held])
        first = next(x for x in folds if x['held_out_task'] == 'task0')
        second = next(x for x in folds2 if x['held_out_task'] == 'task0')
        self.assertEqual(first, second)
        for fold in folds:
            self.assertNotIn(fold['held_out_task'], fold['training_tasks'])

    def test_threshold_ties_cost_limit_and_negative_scores(self):
        scores = np.array([2., 2., 2., 2., .5, .4, -.1, -.2, -.3])
        calibration = a.calibrate_threshold(scores)
        high = scores > calibration['threshold']
        self.assertEqual(calibration['maximum_high_count'], 4)
        self.assertEqual(int(high.sum()), 4)
        self.assertLessEqual(a.LOW + (a.HIGH-a.LOW)*high.mean(), 150)
        tied = a.calibrate_threshold(np.ones(9))
        self.assertEqual(tied['calibrated_high_count'], 0)
        negative = a.calibrate_threshold(-np.arange(1., 10.))
        self.assertEqual(negative['threshold'], 0)
        self.assertEqual(negative['calibrated_high_count'], 0)

    def test_same_histogram_oracle_preserves_negative_gains(self):
        errors = np.array([[.03, .01], [.02, .05], [.04, .06]])
        choices = np.array([0, 1, 1])
        result = a.same_histogram(errors, choices, np.array(['a', 'a', 'a']), repeats=50)
        gain = errors[:, 0] - errors[:, 1]
        self.assertEqual(int((gain < 0).sum()), 2)
        self.assertAlmostEqual(result['oracle_rmse8'], .03)
        self.assertAlmostEqual(result['random_expected_rmse8'], .03 - (2/3) * gain.mean())
        self.assertLess(result['improvement_over_random'], 0)

    def test_bootstrap_preserves_whole_episode_clusters(self):
        _, rows = fixture()
        samples = a.bootstrap_indices(rows, repeats=30)
        episodes = {}
        for i, row in enumerate(rows):
            episodes.setdefault((row['task_name'], row['episode_index']), []).append(i)
        for ix in samples:
            counts = np.bincount(ix, minlength=len(rows))
            for members in episodes.values():
                self.assertEqual(len(set(counts[members].tolist())), 1)

    def test_end_to_end_capacity_controls_and_no_validation_label_tuning(self):
        data, rows = fixture()
        fit, summary, prediction = a.screen(data, rows, alphas=(.1, 1.), resamples=12)
        expected = dict(baseline=41, plus_interaction=42, plus_world=42,
                        plus_residual=42, interaction_only=1, motion_only=8)
        self.assertEqual({k: v['model']['features'] for k, v in fit['methods'].items()}, expected)
        _, val, _ = a.validate(data, rows)
        changed = {k: v.copy() for k, v in data.items()}
        changed['errors_rmse8'][val] = changed['errors_rmse8'][val, ::-1]
        another_fit, another_summary, another_prediction = a.screen(changed, rows, alphas=(.1, 1.), resamples=12)
        self.assertEqual(fit, another_fit)
        for method in a.METHODS:
            np.testing.assert_array_equal(prediction[f'{method}_validation_choice'],
                                          another_prediction[f'{method}_validation_choice'])
            self.assertLessEqual(summary['methods'][method]['validation_calibrated_development']['actual_mean_calls'], 150)
        self.assertFalse(summary['dynamic_sr_measured'])
        self.assertFalse(summary['test_accessed'])
        json.dumps(summary, allow_nan=False)
        json.dumps(fit, allow_nan=False)
        self.assertIn('开发', a.report_zh(summary))


if __name__ == '__main__':
    unittest.main(verbosity=2)
