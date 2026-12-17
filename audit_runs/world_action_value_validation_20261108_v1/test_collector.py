"""CPU integration of the collector's real prefix, readouts and continuations."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import collect
import test_validation_runtime as helpers
from legacy_runtime import adapt_infer, tensors


class IdentityGraph:
    """Exercise GraphLoop's call boundary without allocating a CUDA context."""
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, *args):
        return self.fn(*args)


class CaptureHarness:
    def __init__(self, args):
        self.static_args = args
        self.upstream_calls = 0
        self.action_loop_calls = 0

    def infer_action(self, initial_noise, num_inference_steps=10):
        self.upstream_calls += 1
        latents_action = initial_noise
        context, context_mask, video_cache_k, video_cache_v, action_attention_mask, infer_timesteps_action, infer_deltas_action = self.static_args[1:]
        schedule = range(num_inference_steps)
        for _ in schedule:
            self.action_loop_calls += 1
            latents_action = latents_action + 1
        return dict(action=latents_action)


class CollectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        arms = json.loads((helpers.V2 / 'SCHEDULES.json').read_text())['arms']
        cls.masks = {a['name']: a['mask'] for a in arms}
        cls.masks['full'] = [[False] * 30 for _ in range(10)]

    def flash(self):
        return helpers.ValidationRuntimeTests().flash()

    def test_capture_only_keeps_upstream_and_skips_action_loop(self):
        _, args, _ = helpers.fixture()
        model = CaptureHarness(args)
        capture = collect.CaptureOnly()
        infer = adapt_infer(model, capture)
        result = infer(initial_noise=args[0])
        self.assertEqual(model.upstream_calls, 1)
        self.assertEqual(model.action_loop_calls, 0)
        self.assertEqual(len(capture.args), 8)
        self.assertIs(capture.args[0], args[0])
        self.assertIs(result['action'], args[0])
        for got, expected in zip(capture.args, args):
            self.assertIs(got, expected)
        model.infer_action(initial_noise=args[0])
        self.assertEqual(model.action_loop_calls, 10)

    def test_world_visibility_bool_additive_and_query_cutoff(self):
        _, args, _ = helpers.fixture()
        visible = torch.zeros_like(args[5])
        visible[0, 0] = True
        visible[7, 2] = True
        visible[8:, :5] = True  # Future action queries do not affect this readout.
        visible[:8, 5:] = True  # Action keys must not become world tokens.
        expected = torch.tensor([True, False, True, False, False])
        for mask in (visible, visible[None, None],
                     torch.where(visible, 0., -float('inf')),
                     torch.where(visible, 0., -float('inf'))[None, None]):
            changed = (*args[:5], mask, *args[6:])
            self.assertTrue(torch.equal(collect.visible_world(changed), expected))
        changed = (*args[:5], torch.zeros_like(visible), *args[6:])
        with self.assertRaisesRegex(AssertionError, 'No visible world'):
            collect.visible_world(changed)

    def test_feature_pack_precedes_three_suffixes_and_is_label_independent(self):
        model, args, builds = helpers.fixture(record=True)
        proprio = np.linspace(-1, 1, 14, dtype=np.float32)
        with self.flash(), torch.inference_mode(), patch.object(collect, 'GraphLoop', IdentityGraph):
            segments = collect.ValidationSegments(model, compiled=False)
            prefix = collect.GraphLoop(segments.main_prefix)
            probe = collect.GraphLoop(segments.probe_features)
            controls = collect.GraphLoop(segments.control_features)
            suffixes = {name: collect.GraphLoop(segments.suffix(mask)) for name, mask in self.masks.items()}
            state = collect.graph_state(prefix, args)
            before = [t.clone() for t in tensors(state)]
            self.assertEqual(builds, list(range(30)) + [0, 1, 2])
            features = collect.get_features(state, args, proprio, probe, controls)
            self.assertEqual(len(builds), 33, 'Features must not execute more action blocks')
            self.assertEqual(set(features), set(collect.FEATURE_KEYS))
            for name, shape in collect.FEATURE_SHAPES.items():
                self.assertEqual(features[name].shape, shape)
                self.assertEqual(features[name].dtype, np.float32)
                self.assertTrue(np.isfinite(features[name]).all())
            np.testing.assert_array_equal(features['input'], proprio)
            np.testing.assert_array_equal(features['interaction_raw'],
                                          segments.probe_features(state[7])[:2].numpy())
            np.testing.assert_array_equal(features['residual_raw'][1], features['interaction_raw'][1])
            features_snapshot = {k: v.copy() for k, v in features.items()}
            actions = {}
            for name in collect.ARM_NAMES:
                actions[name] = collect.array(suffixes[name](state[:7], *args[1:]))
                for current, original in zip(tensors(state), before):
                    self.assertTrue(torch.equal(current, original))
            gain = (collect.smoke.errors(actions['exchange1'], actions['full'])['rmse8']
                    - collect.smoke.errors(actions['global50'], actions['full'])['rmse8'])
            self.assertTrue(np.isfinite(gain))
            # Labels are created only from continuations and are not accepted by
            # either get_features or its readout functions.
            for name in actions:
                actions[name].fill(1e6)
            repeated = collect.get_features(state, args, proprio, probe, controls)
            for name in collect.FEATURE_KEYS:
                np.testing.assert_array_equal(repeated[name], features_snapshot[name])
            for current, original in zip(tensors(state), before):
                self.assertTrue(torch.equal(current, original))


if __name__ == '__main__':
    unittest.main(verbosity=2)
