import unittest
from types import SimpleNamespace

import torch

from diagnostic_helpers import capture_steps, compare_kv, cpu, difference, sequence


class DiagnosticTests(unittest.TestCase):
    def test_exact_and_one_element(self):
        a = torch.ones(32, 7)
        b = a.clone(); b[3, 2] += .125
        self.assertTrue(difference(a, a)['exact'])
        result = difference(b, a)
        self.assertEqual(result['changed_elements'], 1)
        self.assertEqual(result['max_abs'], .125)
        self.assertAlmostEqual(result['rmse'], .125 / (32*7)**.5)

    def test_nonfinite_is_recorded_without_json_nan(self):
        import json
        value = difference(torch.tensor([float('nan')]), torch.ones(1))
        self.assertFalse(value['finite'])
        self.assertIsNone(value['rmse'])
        json.dumps(value, allow_nan=False)

    def test_shape_mismatch_recorded(self):
        self.assertFalse(difference(torch.ones(1), torch.ones(2))['shape_equal'])

    def test_first_kv_layer(self):
        a = torch.zeros(30, 2, 2, 3); b = a.clone(); b[19, 1, 0, 2] = 1
        result = compare_kv(b, a)
        self.assertEqual(result['first_different_layer'], 19)
        self.assertEqual(result['layers'][19]['V']['changed_elements'], 1)
        self.assertFalse(result['all_exact'])

    def test_cpu_owns_storage(self):
        source = torch.ones(2)
        owned = cpu({'x': source})
        source.zero_()
        self.assertEqual(owned['x'].tolist(), [1., 1.])

    def test_sequences(self):
        a, b = sequence('recovery'), sequence('historical')
        self.assertEqual(len(a), 8)
        self.assertEqual(len(b), 8)
        self.assertEqual(a[0][1], 1)
        self.assertEqual(b[0][1], 0)
        self.assertEqual(sorted(a), sorted(b))
        self.assertEqual([r[2] for r in a if r[1] == 0], [71, 72, 73, 74])

    def test_budget_counts_include_warmup_and_probes(self):
        for order in ('recovery', 'historical'):
            self.assertEqual((3 + len(sequence(order))) * 10 + 3 * 10, 140)
        self.assertEqual(4 * 140, 560)

    def test_external_capture_preserves_result_and_restores(self):
        def fn(**kw): return kw['latents_action'] * 2
        model = SimpleNamespace(_denoise_action_with_video_cache_compiled=fn)
        value = torch.ones(1, 2, 3)
        with capture_steps(model) as rows:
            result = model._denoise_action_with_video_cache_compiled(latents_action=value, timestep_action=torch.tensor([1000]))
        self.assertTrue(torch.equal(result, value*2))
        self.assertIs(model._denoise_action_with_video_cache_compiled, fn)
        result.zero_()
        self.assertTrue(torch.equal(rows[0]['velocity'], value*2))

    def test_wrapper_restored_after_exception(self):
        def fn(**kw): raise RuntimeError('test')
        model = SimpleNamespace(_denoise_action_with_video_cache_compiled=fn)
        with self.assertRaises(RuntimeError):
            with capture_steps(model):
                model._denoise_action_with_video_cache_compiled(latents_action=torch.ones(1), timestep_action=torch.ones(1))
        self.assertIs(model._denoise_action_with_video_cache_compiled, fn)


if __name__ == '__main__':
    unittest.main()
