"""Independent CPU checks of continuation ownership and observed fresh calls.

These tests exercise the real split implementation with a small BF16 model.
They do not validate CUDA capture, H100 timing, or compiled GPU numerics.
"""
import json
from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F
import types

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import test_probe_runtime as helpers
from legacy_runtime import tensors
from probe_runtime import InteractionSegments
from run_experiment import count_fresh, fp32_signal_reference


def snapshot(tree):
    return [x.detach().clone() for x in tensors(tree)]


class IndependentReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.masks = {x['name']: x['mask'] for x in json.loads((ROOT / 'SCHEDULES.json').read_text())['arms']}

    def flash_context(self):
        return helpers.ProbeRuntimeTest().patched_flash()

    def assert_tree_equal(self, tree, saved):
        current = list(tensors(tree))
        self.assertEqual(len(current), len(saved))
        for actual, expected in zip(current, saved):
            self.assertTrue(torch.equal(actual, expected))

    def test_real_runner_counter_and_low_high_low_keep_prefix(self):
        model, args, _ = helpers.fixture()
        input_saved = snapshot(args)
        original_builder = model.mot._build_expert_attention_io
        with self.flash_context(), torch.inference_mode():
            seg = InteractionSegments(model, compiled=False, probe_enabled=True)
            queries = []
            with count_fresh(model, queries) as seen:
                prefix = seg.prefix(*args)
            self.assertEqual(model.mot._build_expert_attention_io, original_builder)
            self.assertEqual(len(queries), 2)
            self.assert_tree_equal(seg.prefix(*args), snapshot(prefix))
            self.assertEqual(seen, list(range(30)) + [0, 1, 2])
            prefix_saved = snapshot(prefix)
            outputs = []
            for name, suffix_count in [('exchange1', 105), ('global50', 132), ('exchange1', 105)]:
                with count_fresh(model) as suffix_seen:
                    action = seg.suffix(self.masks[name])(prefix[:-1], *args[1:])
                self.assertEqual(len(suffix_seen), suffix_count)
                expected = [layer for row in self.masks[name] for layer, skip in enumerate(row) if not skip]
                self.assertEqual(seen + suffix_seen, expected)
                outputs.append(action.detach().clone())
                self.assert_tree_equal(prefix, prefix_saved)
            self.assertTrue(torch.equal(outputs[0], outputs[2]))
            self.assert_tree_equal(args, input_saved)
            with self.assertRaisesRegex(RuntimeError, 'intentional'):
                with count_fresh(model):
                    raise RuntimeError('intentional')
            self.assertEqual(model.mot._build_expert_attention_io, original_builder)

    def test_world_value_change_is_request_local_and_original_input_immutable(self):
        model, args, _ = helpers.fixture()
        before = snapshot(args)
        changed = list(args)
        changed[4] = [v + .75 for v in args[4]]
        changed = tuple(changed)
        with self.flash_context(), torch.inference_mode():
            seg = InteractionSegments(model, compiled=False, probe_enabled=True)
            first = seg.prefix(*args)
            features_a = first[-1].clone()
            actions_a = {name: seg.suffix(self.masks[name])(first[:-1], *args[1:]).clone()
                         for name in ('exchange1', 'global50')}
            second = seg.prefix(*changed)
            self.assertFalse(torch.equal(features_a, second[-1]))
            for name in ('exchange1', 'global50'):
                action_b = seg.suffix(self.masks[name])(second[:-1], *changed[1:])
                self.assertFalse(torch.equal(actions_a[name], action_b))
            third = seg.prefix(*args)
            self.assertTrue(torch.equal(features_a, third[-1]))
            for name in ('exchange1', 'global50'):
                self.assertTrue(torch.equal(actions_a[name], seg.suffix(self.masks[name])(third[:-1], *args[1:])))
            self.assert_tree_equal(args, before)

    def test_fp32_reference_matches_independent_sdpa_with_real_projection_widths(self):
        generator = torch.Generator().manual_seed(20261107)
        rand = lambda *shape: torch.randn(*shape, generator=generator) * .1
        heads, width, hidden, world_tokens = 24, 3072, 1024, 5
        queries = [(rand(1, 32, width), rand(1, 32, width), rand(1, 32, width),
                    rand(1, 1, hidden)) for _ in range(2)]
        wk, wv = rand(1, world_tokens, width), rand(1, world_tokens, width)
        weight = rand(hidden, width)
        block = types.SimpleNamespace(self_attn=types.SimpleNamespace(o=types.SimpleNamespace(weight=weight)))
        model = types.SimpleNamespace(mot=types.SimpleNamespace(num_heads=heads),
                                      action_expert=types.SimpleNamespace(blocks=[block] * 30))
        mask = torch.ones(32, world_tokens + 32, dtype=torch.bool)
        mask[::2, world_tokens + 2::3] = False

        def sdpa(q, k, v, visibility):
            def split(x):
                return x.reshape(1, -1, heads, width // heads).transpose(1, 2)
            result = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=visibility)
            return result.transpose(1, 2).reshape(1, 8, width)

        influences = []
        for q, k, v, _gate in queries:
            joint = sdpa(q[:, :8], torch.cat((wk, k), 1), torch.cat((wv, v), 1), mask[:8])
            action = sdpa(q[:, :8], k, v, mask[:8, world_tokens:])
            influences.append(joint - action)
        delta = F.linear(influences[1] - influences[0], weight) * queries[1][3]
        expected = float(delta.square().mean().sqrt())
        self.assertGreater(expected, 0.)
        for current_mask in (mask, mask[None, None]):
            args = (None, None, None, [wk] * 30, [wv] * 30, current_mask)
            result = fp32_signal_reference(model, args, queries, [expected * 1.1, .2])
            self.assertAlmostEqual(result['reference_numerator'] / expected, 1., places=5)
            self.assertAlmostEqual(result['numerator_relative_difference'], .1, places=5)
            self.assertAlmostEqual(result['diagnostic_normalized_reference'], expected / .2, places=6)


if __name__ == '__main__':
    unittest.main()
