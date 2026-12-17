import unittest
import numpy as np
import torch
from joint_runtime import HoldVideo
from analyze import interaction


class JointTests(unittest.TestCase):
    def test_graph_alias_ownership_and_causal_skip(self):
        buffer = torch.zeros(3)
        calls = []
        def graph(value):
            calls.append(value)
            buffer.fill_(value)
            return ([buffer], [buffer])
        policy = HoldVideo(graph, 4)
        policy(value=0)
        anchor = policy(value=1)
        buffer.fill_(1234)  # Another graph replay overwrites graph-owned output.
        self.assertEqual(float(anchor[0][0][0]), 1.)
        self.assertEqual(float(policy(value=-999)[0][0][0]), 1.)
        self.assertEqual(float(policy(value=-888)[0][0][0]), 1.)
        self.assertEqual(calls, [0, 1])
        self.assertEqual(policy.info['cache_age'], 2)
        policy.reset()
        self.assertEqual(float(policy(value=10)[0][0][0]), 10.)
        self.assertEqual(policy.info['cache_age'], 0)

    def test_fresh_mode_and_period_rates(self):
        expected = {1:19, 2:11, 3:8, 4:6}
        for period, count in expected.items():
            calls = []
            def fresh(value):
                calls.append(value)
                return ([torch.tensor(value)], [torch.tensor(value)])
            policy = HoldVideo(fresh, period)
            for i in range(19):
                policy(value=i)
            self.assertEqual(len(calls), count)

    def test_additive_aligned_errors_are_not_nonlinear_interaction(self):
        b = np.zeros((32, 14))
        r = interaction(b, b+1, b+2, b+3)
        self.assertEqual(r['interaction_rmse8'], 0)
        self.assertEqual(r['excess_over_additive_mse8'], 0)
        self.assertEqual(r['error_alignment_term8'], 4)
        self.assertEqual(r['combined_mse8'], 9)

    def test_true_interaction_and_first8_scope(self):
        b = np.zeros((32, 14))
        c = b+4
        c[8:] = 999
        r = interaction(b, b+1, b+2, c)
        self.assertEqual(r['interaction_rmse8'], 1)
        self.assertEqual(r['excess_over_additive_mse8'], 7)


if __name__ == '__main__':
    unittest.main(verbosity=2)
