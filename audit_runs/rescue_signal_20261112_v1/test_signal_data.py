"""Checks for causal pairing, grouped splits, and tied-score evaluation bias."""
import unittest
import numpy as np
from rescue_common import ROOT, read, match_prefix
from analyze import fit_predict, topk_weights, metrics


class SignalDataTests(unittest.TestCase):
    def test_actual_pairs_match_at_decision(self):
        rows=read(ROOT/'LABELS.json')['rows']
        self.assertEqual(len(rows),20)
        self.assertEqual(sum(r['delta_sr']>0 for r in rows),5)
        for r in rows:
            self.assertEqual(len(r['extra_high_steps']),1)
            self.assertTrue(match_prefix(read(r['low_file']),read(r['high_file']),r['index']))

    def test_continuation_label_has_high_budget_history(self):
        rows=read(ROOT/'STATES.json')['rows']
        second=[r for r in rows if r['task']=='handover_block' and r['index']==1]
        self.assertEqual(len(second),1)
        self.assertEqual(second[0]['previous_budget'],165)

    def test_no_label_or_current_full_action_in_feature_state(self):
        for r in read(ROOT/'STATES.json')['rows']:
            self.assertFalse({'delta_sr','success','high_success','low_success','action','current_action'}&r.keys())
            self.assertNotIn('action',r['current'])

    def test_tie_breaking_is_order_independent(self):
        y=np.array([True,False,False,False])
        for k in range(1,5):
            self.assertAlmostEqual(float(topk_weights(np.zeros(4),k)@y),k/4)

    def test_group_overlap_rejected(self):
        with self.assertRaises(AssertionError):
            fit_predict(np.ones((2,1)),np.array([True,False]),np.array([True,False]),
                        np.array([False,True]),np.array(['same','same']),10)

    def test_test_labels_cannot_affect_fit(self):
        x=np.arange(12).reshape(4,3).astype(float)
        y=np.array([True,False,True,False]);g=np.array(['a','b','c','c'])
        tr=np.array([True,True,False,False]);te=~tr
        a=fit_predict(x,y,tr,te,g,10)
        y[te]=~y[te]
        np.testing.assert_array_equal(a,fit_predict(x,y,tr,te,g,10))


if __name__=='__main__':unittest.main()
