import unittest
from build import labels, features, progress_at, FEATURE_WIDTHS


class LabelsTest(unittest.TestCase):
    def test_timeout_not_time_to_success(self):
        result = labels(dict(success=False, final_steps=400), dict(success=True, final_steps=72))
        self.assertEqual(result['success_delta'], -1)
        self.assertIsNone(result['steps_saved_by_high_if_both_success'])

    def test_steps_only_both_success(self):
        result = labels(dict(success=True, final_steps=72), dict(success=True, final_steps=80))
        self.assertEqual(result['steps_saved_by_high_if_both_success'], 8)
        self.assertEqual(result['success_delta'], 0)

    def test_future_metric_cannot_enter_features(self):
        meta = dict(before_any_suffix_labels=True, history_valid=True,
                    features={k: [1.] * width for k, width in FEATURE_WIDTHS.items()})
        self.assertIn('temporal_ratio', features(meta))
        meta['features']['final_success'] = [1.]
        with self.assertRaises(AssertionError): features(meta)

    def test_feature_timestamp_required(self):
        with self.assertRaises(AssertionError): features(dict(before_any_suffix_labels=False, history_valid=True))

    def test_early_termination_is_missing_not_invented_progress(self):
        fork = dict(case=dict(plan_index=4), progress_trace=[dict(plan_index=5, contact_count=0, nearest_contact_distance=None)])
        self.assertIsNone(progress_at(fork, 2))
        self.assertIsNone(progress_at(fork, 1)['nearest_contact_distance'])


if __name__ == '__main__': unittest.main()
