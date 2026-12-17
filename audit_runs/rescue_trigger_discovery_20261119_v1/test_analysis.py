import unittest
import numpy as np

from evaluate import describe_predictions, fit_ridge, ridge_predict, scene_weights, quantized


class AnalysisChecks(unittest.TestCase):
    def test_conditional_random_exact_probability(self):
        rows = [dict(scene_key='s',label=y) for y in (1,0,0)]
        s = describe_predictions(rows, [True,True,False])
        self.assertAlmostEqual(s['scene_matched_count_random_expected_gain'], 2/3)
        self.assertAlmostEqual(s['scene_matched_random_probability_at_least_observed'], 2/3)

    def test_scene_weight_does_not_grow_with_window_count(self):
        w = scene_weights(['a','a','a','b'])
        self.assertAlmostEqual(w[:3].sum(), w[3])

    def test_ridge_training_missing_columns_and_scene_replication(self):
        rows = [dict(scene_key=str(i),label=y,features={'x':x,'unavailable':None})
                for i,(x,y) in enumerate(((0,-1),(1,0),(2,1)))]
        a=fit_ridge(rows,['x','unavailable'])
        self.assertEqual(a['features'], ['x'])
        b=fit_ridge(rows+[rows[0]],['x','unavailable'])
        self.assertAlmostEqual(ridge_predict(a,{'x':1.5}),ridge_predict(b,{'x':1.5}),places=12)
        self.assertTrue(np.isfinite(ridge_predict(a,{'x':None})))

    def test_near_saturation_gripper_noise_is_not_a_signal(self):
        self.assertEqual(quantized('current_gripper_max',0.999422),
                         quantized('current_gripper_max',0.999657))


if __name__ == '__main__':
    unittest.main()
