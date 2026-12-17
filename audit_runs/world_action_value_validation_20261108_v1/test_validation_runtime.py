"""CPU contracts on the frozen real split/ACS implementation and a BF16 toy."""
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent
V2 = AUDITS / 'world_action_value_probe_20261108_v2'
BASE = AUDITS / 'action_residual_acs_20261019_v1'
sys.path[:0] = [str(ROOT), str(BASE), str(V2)]
import validation_runtime as validation
import runtime
from legacy_runtime import tensors

spec = importlib.util.spec_from_file_location('_validation_toy_fixture', V2 / 'test_probe_runtime.py')
helpers = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = helpers
spec.loader.exec_module(helpers)


def fixture(record=False):
    model, args, builds = helpers.fixture(record=record)
    model.infer_action_scheduler.num_train_timesteps = 1000
    return model, args, builds


def snapshot(tree):
    return [t.clone() for t in tensors(tree)]


class ValidationRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        arms = json.loads((V2 / 'SCHEDULES.json').read_text())['arms']
        cls.masks = {a['name']: a['mask'] for a in arms}
        cls.masks['full'] = [[False] * 30 for _ in range(10)]

    def flash(self, calls=None):
        module = types.ModuleType('fastwam.models.wan22.mot')
        def wrapped(**kwargs):
            if calls is not None:
                calls.append((kwargs['q'].shape[1], kwargs['k'].shape[1]))
            return helpers.cpu_flash(**kwargs)
        module.flash_attention = wrapped
        return patch.dict(sys.modules, {module.__name__: module})

    def assert_tree_equal(self, a, b):
        left, right = list(tensors(a)), list(tensors(b))
        self.assertEqual(len(left), len(right))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(left, right)))

    def test_historical_baseline_and_native_clean0_exact(self):
        model, args, builds = fixture(True)
        with self.flash(), torch.inference_mode():
            seg = validation.ValidationSegments(model)
            out = seg.main_prefix(*args)
            self.assertEqual(len(out), 9)
            self.assertEqual(len(out[7]), 11)
            self.assertEqual(len(out[8]), 5)
            self.assertEqual(builds, list(range(30)) + [0, 1, 2])
            # The tiny fixture has 28 channels; the unrelated historical 960-D
            # compressor needs >=32. Only bypass that unused high-D feature.
            with patch.object(validation.feature_source, 'world_signal', return_value=torch.zeros(960)):
                old = validation.feature_source.FeatureSegments(model).prefix(*args, proprio=torch.zeros(14))
            self.assert_tree_equal(out[:7], old.continuation)
            self.assertTrue(torch.equal(out[8][-1], old.coarse_clean0))
            got = seg.control_features(out[8], args[4][2], torch.ones(5, dtype=torch.bool))
            self.assertTrue(torch.equal(got[0], old.features['feature_probe19']))
            self.assertTrue(torch.equal(got[1], old.features['feature_coarse_motion']))
            for value, size in zip(got, (19, 8, 2, 2)):
                self.assertEqual(value.shape, (size,))
                self.assertEqual(value.dtype, torch.float32)
                self.assertTrue(torch.isfinite(value).all())

    def test_three_suffixes_exact_calls_and_read_only_features(self):
        model, args, builds = fixture(True)
        calls = []
        with self.flash(calls), torch.inference_mode():
            seg = validation.ValidationSegments(model)
            out = seg.main_prefix(*args)
            original = snapshot(out)
            before = len(builds)
            p = seg.probe_features(out[7])
            c = seg.control_features(out[8], args[4][2], torch.ones(5, dtype=torch.bool))
            self.assertEqual(len(builds), before)
            self.assertEqual(calls[-2:], [(8, 32), (8, 32)])
            self.assert_tree_equal(out, original)
            self.assertTrue(torch.equal(p, seg.probe_features(out[7])))
            self.assert_tree_equal(c, seg.control_features(out[8], args[4][2], torch.ones(5, dtype=torch.bool)))
            self.assert_tree_equal(out, original)
            for name, expected_count in (('exchange1', 138), ('global50', 165), ('full', 300)):
                mask = self.masks[name]
                before = len(builds)
                resumed = seg.suffix(mask)(out[:7], *args[1:])
                observed = list(range(30)) + [0, 1, 2] + builds[before:]
                expected = [layer for row in mask for layer, skip in enumerate(row) if not skip]
                self.assertEqual(observed, expected)
                self.assertEqual(len(observed), expected_count)
                fixed = runtime.ActionLoop(model, mask=mask)(*args)
                self.assertTrue(torch.equal(resumed, fixed))
                self.assert_tree_equal(out, original)

    def test_world_visibility_and_residual_control(self):
        model, args, _ = fixture()
        with self.flash(), torch.inference_mode():
            seg = validation.ValidationSegments(model)
            out = seg.main_prefix(*args)
            visible = torch.tensor([True, False, True, False, False])
            world = args[4][2].clone()
            baseline = seg.control_features(out[8], world, visible)
            expected = world[:, visible].float().square().mean().sqrt()
            self.assertTrue(torch.equal(baseline[3], torch.stack((expected, expected.new_ones(())))))
            world[:, ~visible] = 1000
            changed_hidden = seg.control_features(out[8], world, visible)
            self.assertTrue(torch.equal(baseline[3], changed_hidden[3]))
            world[:, visible] *= 2
            changed_visible = seg.control_features(out[8], world, visible)
            torch.testing.assert_close(changed_visible[3][0], baseline[3][0] * 2, rtol=0, atol=0)
            empty = seg.control_features(out[8], world, torch.zeros(5, dtype=torch.bool))
            self.assertTrue(torch.isnan(empty[3][0]))
            r0, r1 = out[8][1][2][:, :8].float(), out[8][3][2][:, :8].float()
            expected_r = torch.stack(((r1 - r0).square().mean().sqrt(), r1.square().mean().sqrt()))
            self.assertTrue(torch.equal(baseline[2], expected_r))
            self.assertTrue(torch.equal(baseline[2][1], seg.probe_features(out[7])[1]))

    def test_fullgraph_eager_readouts_and_a_b_a(self):
        model, args, _ = fixture()
        with self.flash(), torch.inference_mode():
            seg = validation.ValidationSegments(model)
            main = torch.compile(seg.main_prefix, backend='eager', fullgraph=True)
            probe = torch.compile(seg.probe_features, backend='eager', fullgraph=True)
            control = torch.compile(seg.control_features, backend='eager', fullgraph=True)
            visible = torch.ones(5, dtype=torch.bool)
            a = main(*args)
            fa = probe(a[7])
            ca = control(a[8], args[4][2], visible)
            b = main(args[0] + .25, *args[1:])
            fb = probe(b[7])
            self.assertFalse(torch.equal(fa, fb))
            aa = main(*args)
            self.assert_tree_equal(a, aa)
            self.assertTrue(torch.equal(fa, probe(aa[7])))
            self.assert_tree_equal(ca, control(aa[8], args[4][2], visible))


if __name__ == '__main__':
    unittest.main(verbosity=2)
