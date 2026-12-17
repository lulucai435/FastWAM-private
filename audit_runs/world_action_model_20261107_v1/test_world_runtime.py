"""Small CPU model fixture verifies branch accounting and invocation semantics."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

import world_runtime as wr

torch.set_num_threads(1)


class Expert:
    def __init__(self, layers=2):
        self.blocks = list(range(layers))

    def prepare(self, action_tokens, timestep, context, context_mask):
        return action_tokens, None, timestep, context, context_mask, None

    def post(self, x):
        return x * .2


class Mot:
    num_layers = 2
    num_heads = 2

    def _build_expert_attention_io(self, expert, block, x, freqs, t_mod):
        q = x * (.8 + .1 * block) + t_mod.reshape(-1, 1, 1) * .02
        k, v = x * .7, x * 1.1
        return q, k, v, x, .3, .01, .2, .4, None

    def _apply_expert_post_block_tensor(self, block, residual_x, mixed_attn_out,
            gate_msa, shift_mlp, scale_mlp, gate_mlp, context, context_mask):
        x = residual_x + gate_msa * mixed_attn_out
        return x + gate_mlp * torch.tanh(x * (1 + scale_mlp) + shift_mlp)


class Scheduler:
    def step(self, pred, delta, latents):
        return latents + pred * delta


def native_reference(model, args):
    latents, context, context_mask, vk, vv, mask, ts, ds = args
    expert, mot = model.action_expert, model.mot
    for t, delta in zip(ts, ds):
        x, _, tm, ctx, cm, freqs = expert.prepare(latents, t.unsqueeze(0), context, context_mask)
        for layer, block in enumerate(expert.blocks):
            q, k, v, residual, gate, shift, scale, mlp_gate, _ = mot._build_expert_attention_io(
                expert, block, x, freqs, tm)
            split = lambda z: z.reshape(z.shape[0], z.shape[1], mot.num_heads, -1).permute(0, 2, 1, 3)
            out = F.scaled_dot_product_attention(split(q), split(torch.cat([vk[layer], k], 1)),
                                                split(torch.cat([vv[layer], v], 1)), attn_mask=mask)
            out = out.permute(0, 2, 1, 3).reshape_as(x)
            x = mot._apply_expert_post_block_tensor(block, residual, out, gate, shift, scale, mlp_gate, ctx, cm)
        latents = model.infer_action_scheduler.step(expert.post(x), delta, latents)
    return latents


class WholeModelWorldTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261107)
        self.model = SimpleNamespace(mot=Mot(), action_expert=Expert(),
                                     infer_action_scheduler=Scheduler(), device=torch.device('cpu'))
        draw = lambda *shape: torch.randn(*shape, dtype=torch.float64)
        self.args = (draw(1, 3, 8), draw(1, 2, 8), torch.ones(1, 2, dtype=torch.bool),
                     tuple(draw(1, 5, 8) for _ in range(2)), tuple(draw(1, 5, 8) for _ in range(2)),
                     torch.ones(3, 8, dtype=torch.bool), torch.linspace(1., .1, 10, dtype=torch.float64),
                     torch.full((10,), -.1, dtype=torch.float64))

    def make(self, mode='world_cache', **kwargs):
        loop = wr.WorldActionLoop(self.model, mode=mode, backend='reference', count=True, **kwargs)
        loop.validate_inputs(self.args)
        return loop

    def test_native_no_mask_and_fresh_split_reconstruct_full_model(self):
        native = native_reference(self.model, self.args)
        for mode in ('joint_no_mask', 'fresh_split'):
            loop = self.make(mode)
            torch.testing.assert_close(loop(*self.args), native, rtol=1e-12, atol=1e-12)
            expected = (dict(block=20, joint=20, world=0, action=0, world_cache_hit=0)
                        if mode == 'joint_no_mask' else
                        dict(block=20, joint=0, world=20, action=20, world_cache_hit=0))
            self.assertEqual(loop.counts, expected)

    def test_actual_branch_calls_and_terminal_refresh(self):
        original = wr.partition.reference_branch
        for refresh in ((0, 2, 4, 6, 8, 9), (0, 4, 8, 9)):
            called = []
            def spy(q, k, v):
                called.append(k.shape[-2])
                return original(q, k, v)
            with patch.object(wr.partition, 'reference_branch', spy):
                loop = self.make(refresh_steps=refresh)
                loop(*self.args)
            expected = []
            for step in range(10):
                for layer in range(2):
                    if step in refresh:
                        expected.append(5)
                    expected.append(3)
            self.assertEqual(called, expected)
            self.assertEqual(loop.counts, dict(block=20, joint=0, world=2*len(refresh), action=20,
                                              world_cache_hit=20-2*len(refresh)))
            self.assertEqual(called[-4:], [5, 3, 5, 3])

    def test_all_fresh_world_cache_matches_fresh_split(self):
        a = self.make(refresh_steps=tuple(range(10)))
        b = self.make('fresh_split')
        torch.testing.assert_close(a(*self.args), b(*self.args), rtol=0, atol=0)

    def test_reset_across_different_world_inputs_and_immutable_inputs(self):
        loop = self.make()
        tensors = lambda args: [args[0], args[1], args[2], *args[3], *args[4], *args[5:]]
        copies = [x.clone() for x in tensors(self.args)]
        original = loop(*self.args).clone()
        changed = list(self.args); changed[4] = tuple(x + .5 for x in self.args[4]); changed = tuple(changed)
        loop.validate_inputs(changed)
        other = loop(*changed)
        self.assertFalse(torch.equal(original, other))
        loop.validate_inputs(self.args)
        torch.testing.assert_close(loop(*self.args), original, rtol=0, atol=0)
        self.assertEqual(loop.counts['world'], 12)
        for before, after in zip(copies, tensors(self.args)):
            torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_validation_rejects_nontrivial_mask_and_requires_preflight(self):
        loop = wr.WorldActionLoop(self.model, backend='reference')
        with self.assertRaises(RuntimeError):
            loop(*self.args)
        changed = list(self.args); changed[5] = changed[5].clone(); changed[5][0, 0] = False
        with self.assertRaises(AssertionError):
            loop.validate_inputs(tuple(changed))

    def test_refresh_contract_and_counter_compile_guard(self):
        for steps in ((1, 9), (0, 2, 4, 6, 8), (0, 9, 9), (0, 9, 10)):
            with self.assertRaises(ValueError):
                wr.WorldActionLoop(self.model, refresh_steps=steps)
        with self.assertRaises(ValueError):
            wr.WorldActionLoop(self.model, compiled=True, count=True)

    def test_fullgraph_trace_accepts_fresh_and_cached_signatures(self):
        # Dynamo eager backend validates graph construction on CPU. The GPU
        # job must still gate real Inductor/FlashAttention and CUDA Graph math.
        real_compile = torch.compile
        def compile_for_cpu(fn, **kwargs):
            self.assertTrue(kwargs['fullgraph'])
            self.assertFalse(kwargs['dynamic'])
            return real_compile(fn, backend='eager', fullgraph=True, dynamic=False)
        with patch.object(wr.torch, 'compile', compile_for_cpu):
            loop = wr.WorldActionLoop(self.model, mode='world_cache', compiled=True, backend='reference')
        loop.validate_inputs(self.args)
        expected = self.make()(*self.args)
        torch.testing.assert_close(loop(*self.args), expected, rtol=0, atol=0)
        torch.testing.assert_close(loop(*self.args), expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
