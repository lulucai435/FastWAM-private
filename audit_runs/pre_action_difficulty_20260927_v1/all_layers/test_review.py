import copy
import unittest
import numpy as np

from review_layers import feature_reference, fit_reference, association_reference, metrics_reference, spread_reference
from feature_defs import current_features
from models import ridge_predict, metrics
from analyze_layers import association, spread


class ReviewTests(unittest.TestCase):
    def test_feature_reference_normal_zero_constant(self):
        rng = np.random.default_rng(172)
        examples = [rng.normal(size=(9,15)),np.ones((9,15)),np.zeros((9,15))]
        examples[0][0]=0
        for h in examples:
            np.testing.assert_allclose(feature_reference(h),current_features(h)[0],rtol=1e-10,atol=1e-10)

    def test_reference_ridge_matches_production(self):
        rng = np.random.default_rng(173)
        x,y = rng.normal(size=(40,2)),rng.normal(size=40)
        actual,_ = ridge_predict(x[:30],y[:30],x[30:])
        np.testing.assert_allclose(fit_reference(x[:30],y[:30],x[30:]),actual,atol=1e-12,rtol=1e-12)

    def test_review_detects_corrupted_association_metrics_and_spread(self):
        rng = np.random.default_rng(174)
        tasks = np.repeat(['a','b','c'],10)
        s,c,y,p = [rng.normal(size=30) for _ in range(4)]
        assoc = association(c,y,tasks,s)
        met = metrics(y,p,tasks)
        sp = spread(y,tasks)
        association_reference(c,y,tasks,s,assoc)
        association_reference(np.ones(30),y,tasks,s,association(np.ones(30),y,tasks,s))
        metrics_reference(y,p,tasks,met)
        spread_reference(y,tasks,sp)
        bad = copy.deepcopy(assoc)
        bad['pooled_rho'] += .1
        with self.assertRaises(AssertionError):
            association_reference(c,y,tasks,s,bad)
        bad = copy.deepcopy(met)
        bad['macro_task_mae'] += .1
        with self.assertRaises(AssertionError):
            metrics_reference(y,p,tasks,bad)
        bad = copy.deepcopy(sp)
        bad['task_mean_spread'] += .1
        with self.assertRaises(AssertionError):
            spread_reference(y,tasks,bad)

    def test_spread_excludes_cells_below_three_states(self):
        y=np.array([1.,3.,2.,4.,6.])
        tasks=np.array(['small','small','large','large','large'])
        reported=spread(y,tasks)
        self.assertEqual(reported['eligible_tasks'],1)
        self.assertIsNone(reported['task_mean_spread'])
        spread_reference(y,tasks,reported)
        spread_reference(np.array([]),np.array([],dtype=str),spread(np.array([]),np.array([],dtype=str)))


if __name__=='__main__':
    unittest.main()
