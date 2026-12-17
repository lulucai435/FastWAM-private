import unittest
import numpy as np
import torch
from signal_runtime import action_projection, action_summary, cached_clean
from analyze import association, ranks, weights


class SignalTest(unittest.TestCase):
    def test_action_nullspace_is_rejected_even_with_large_hidden_change(self):
        ow = torch.eye(4); hw = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]])
        delta = torch.tensor([[[0., 0., 50., 30.]]]); gate = torch.ones_like(delta)
        hidden, action = action_projection(delta, gate, ow, hw, 1.)
        self.assertGreater(float(hidden.norm()), 0.)
        self.assertEqual(float(action.norm()), 0.)

    def test_linear_projection_matches_fixed_residual_output_change(self):
        torch.manual_seed(42); x = torch.randn(1, 8, 4); d = torch.randn_like(x)
        ow = torch.randn(4, 4); hw = torch.randn(14, 4); g = torch.randn(1, 1, 4)
        h, a = action_projection(d, g, ow, hw, .7)
        expected = -.7 * ((x + h) @ hw.T - x @ hw.T)
        torch.testing.assert_close(a, expected)

    def test_identical_world_zero_and_inputs_unchanged(self):
        d = torch.zeros(1, 8, 4); g = torch.ones(1, 1, 4); before = g.clone()
        h, a = action_projection(d, g, torch.eye(4), torch.ones(14, 4), .5)
        self.assertEqual(torch.count_nonzero(a), 0); self.assertTrue(torch.equal(g, before))

    def test_executed_tokens_and_gripper_columns(self):
        x = torch.zeros(1, 32, 14); x[:, 8:] = 100
        self.assertEqual(float(action_summary(x).sum()), 0.)
        x[0, 2, 6] = 3.
        self.assertEqual(float(action_summary(x)[2]), 3.)
        self.assertEqual(float(action_summary(x)[3]), 0.)

    def test_cached_probe_reads_existing_residuals_only(self):
        from types import SimpleNamespace as N
        x = torch.ones(1, 32, 14); cache = tuple(torch.ones_like(x) for _ in range(30))
        state = (torch.zeros_like(x), x, None, None, None, None, cache)
        model = N(infer_action_scheduler=N(num_train_timesteps=10), action_expert=N(post=lambda a:a))
        args = (None,)*6 + (torch.tensor([10., 5.]),)
        clean = cached_clean(model, state, args)
        self.assertTrue(torch.equal(clean, torch.full_like(clean, -14.)))
        self.assertTrue(torch.equal(x, torch.ones_like(x)))

    def test_rank_ties_and_episode_balancing(self):
        np.testing.assert_array_equal(ranks([2, 2, 4, 1]), [1.5, 1.5, 3, 0])
        rows = [dict(task='a', episode='a0')]*5 + [dict(task='a', episode='a1')] + [dict(task='b', episode='b0')]
        w = weights(rows); self.assertAlmostEqual(w[:5].sum(), .25); self.assertAlmostEqual(w[-1], .5)

    def test_ranking_only_selects_predetermined_count(self):
        rows = [dict(task='a', episode='a0', distance={'97':float(i)}) for i in range(1, 10)]
        good = association(rows, list(range(9)))
        bad = association(rows, list(reversed(range(9))))
        self.assertEqual(good['episodes'][0]['high_count'], bad['episodes'][0]['high_count'])
        self.assertGreater(good['same_count_advantage'], bad['same_count_advantage'])


if __name__ == '__main__': unittest.main()
