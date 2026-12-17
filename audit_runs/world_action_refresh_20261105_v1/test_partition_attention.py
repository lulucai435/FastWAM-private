import unittest
import torch
from partition_attention import AttentionSequence, reference_branch, merge


class PartitionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7651)
        self.q = torch.randn(4, 1, 3, 8, dtype=torch.float64)
        self.wk, self.wv = [torch.randn(1, 5, 8, dtype=torch.float64) for _ in range(2)]
        self.ak, self.av = [torch.randn(4, 1, 3, 8, dtype=torch.float64) for _ in range(2)]
        self.mask = torch.ones(3, 8, dtype=torch.bool)
        self.args = self.q, self.wk, self.wv, self.ak, self.av, self.mask

    def loop(self, mode, refresh=(True, False, True, False)):
        return AttentionSequence(mode, refresh, nheads=2, backend='reference', count=True)

    def test_fresh_split_reconstructs_joint_and_normalization(self):
        a, b = self.loop('native_joint'), self.loop('fresh_split')
        torch.testing.assert_close(a(*self.args), b(*self.args), rtol=1e-12, atol=1e-12)

    def test_cache_hits_do_not_call_world(self):
        loop = self.loop('world_cache')
        loop(*self.args)
        self.assertEqual(loop.counts, dict(world=2, action=4, world_cache_hit=2))
        # Count backend calls by token count: cache hits invoke action only.
        real = loop.branch
        calls = []
        def checked(q, k, v):
            calls.append(k.shape[-2])
            return real(q, k, v)
        loop.branch = checked
        loop(*self.args)
        self.assertEqual(calls, [5, 3, 3, 5, 3, 3])

    def test_cache_reset_and_input_immutability(self):
        loop = self.loop('world_cache')
        before = [t.clone() for t in self.args]
        first = loop(*self.args)
        torch.testing.assert_close(first, loop(*self.args), rtol=0, atol=0)
        for a, b in zip(before, self.args):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_stationary_query_makes_world_cache_exact(self):
        args = (self.q[0:1].expand_as(self.q), *self.args[1:])
        torch.testing.assert_close(self.loop('world_cache')(*args),
                                   self.loop('native_joint')(*args), rtol=1e-12, atol=1e-12)

    def test_whole_cache_reuses_old_output_even_when_action_changes(self):
        loop = self.loop('attention_cache')
        out = loop(*self.args)
        self.assertTrue(torch.equal(out[0], out[1]))
        self.assertTrue(torch.equal(out[2], out[3]))
        self.assertEqual(loop.counts, dict(joint=2, attention_cache_hit=2))
        self.assertFalse(torch.equal(self.loop('world_cache')(*self.args)[0],
                                     self.loop('world_cache')(*self.args)[1]))

    def test_empty_cache_rejected(self):
        with self.assertRaises(AssertionError):
            self.loop('world_cache', (False, True))


if __name__ == '__main__':
    unittest.main()
