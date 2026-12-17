"""CPU checks for input identity, resume, and cache arithmetic controls."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

import collect


class Integrity(unittest.TestCase):
    def test_input_roles_order_optional_archive_and_subset(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            observation = root / 'input.npz'
            np.savez(observation, value=np.arange(3))
            common = dict(file=str(observation), observation_sha256=collect.sha(observation),
                          episode_index=137, frame_index=0, task_index=0)
            rows = [dict(common, id=0, split='screen', evaluation_role='screen'),
                    dict(common, id=24, split='reproduction', evaluation_role='reproduction_gate',
                         archive_dir='/old/archive', arm_names=['full'])]
            path = root / 'COHORT.json'
            collect.dump(path, dict(rows=rows))
            self.assertEqual([r['id'] for r in collect.load_rows(path)], [24, 0])
            arms = [dict(name='full'), dict(name='candidate')]
            self.assertEqual(collect.select_arms(arms, rows[1]), [arms[0]])
            with self.assertRaises(AssertionError):
                collect.select_arms(arms, dict(rows[1], arm_names=['unknown']))
            rows[1].pop('archive_dir')
            collect.dump(path, dict(rows=rows))
            with self.assertRaises(AssertionError):
                collect.load_rows(path)

    def test_precision_field_and_actual_call_budget(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / 'SCHEDULES.json'
            arms = [dict(name='full', mask=np.zeros((10, 30), dtype=bool).tolist(), calls=300),
                    dict(name='full_fp32', mask=np.zeros((10, 30), dtype=bool).tolist(),
                         calls=300, cache_dtype='float32_delta')]
            collect.dump(path, dict(arms=arms))
            loaded = collect.load_arms(path)
            self.assertEqual([r['cache_dtype'] for r in loaded], ['bfloat16', 'float32_delta'])
            arms[1]['cache_dtype'] = 'float32_network'
            collect.dump(path, dict(arms=arms))
            with self.assertRaises(AssertionError):
                collect.load_arms(path)

    def test_metrics_distinguish_executed_prefix_and_unused_tail(self):
        reference = np.zeros((32, 14), dtype=np.float32)
        actions = np.stack([reference.copy(), reference.copy()])
        actions[0, 8:] = 1
        actions[1, :8] = 2
        metrics = collect.error_metrics(actions, reference)
        np.testing.assert_array_equal(metrics['rmse8'], [0, 2])
        np.testing.assert_allclose(metrics['rmse32'], [np.sqrt(.75), 1])

    def test_resume_verifies_runtime_and_row_metadata(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            runtime = folder / 'RUNTIME.json'
            collect.dump(runtime, dict(runtime='original'))
            row = dict(id=0, observation_sha256='observation')
            identity = dict(manifest_sha256='manifest', schedules_sha256='schedule')
            collect.save_npz(folder / 'arrays.npz', actions=np.zeros((1, 32, 14)))
            collect.dump(folder / 'STATE.json', dict(input=row, runtime_files={str(runtime):collect.sha(runtime)}))
            collect.dump(folder / 'COMPLETE.json', dict(**identity, input_sha256='observation',
                files={n:collect.sha(folder / n) for n in ('arrays.npz', 'STATE.json')}))
            self.assertTrue(collect.checked(folder, identity, row))
            with self.assertRaises(AssertionError):
                collect.checked(folder, identity, dict(row, id=1))
            collect.dump(runtime, dict(runtime='changed'))
            with self.assertRaises(AssertionError):
                collect.checked(folder, identity, row)

    def test_counter_requires_full_ordered_300_positions(self):
        mask = np.zeros((10, 30), dtype=bool)
        mask[2:, 1:] = True
        counter = collect.CallCounter(mask)
        for step in range(10):
            for layer in range(30):
                counter(step, layer, None, None, None, mask[step, layer])
        self.assertEqual(counter.finish(), 68)
        with self.assertRaises(AssertionError):
            collect.CallCounter(mask).finish()


class PrecisionControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(collect.BASE))
        import torch
        import runtime_controls
        cls.torch = torch
        cls.controls = runtime_controls

    def test_fp32_age_zero_reconstructs_bf16_pair(self):
        torch = self.torch
        before = torch.tensor([6.59375], dtype=torch.bfloat16)
        after = torch.tensor([-.291015625], dtype=torch.bfloat16)
        self.assertFalse(torch.equal(before + (after - before), after))
        residual = self.controls.store_delta(before, after)
        self.assertEqual(residual.dtype, torch.float32)
        self.assertTrue(torch.equal(self.controls.apply_delta(before, residual), after))

    def test_actual_step_preserves_fresh_outputs_and_applies_stale_delta(self):
        torch = self.torch
        after = torch.tensor([[[6.59375]]], dtype=torch.bfloat16)
        target = torch.tensor([[[-.291015625]]], dtype=torch.bfloat16)

        class Expert:
            blocks = [None] * 30
            def prepare(self, action_tokens, **kwargs):
                return action_tokens, None, None, None, None, None
            def post(self, x):
                return x

        class Mot:
            num_layers = 30
            num_heads = 1
            def _build_expert_attention_io(self, x, **kwargs):
                return x, x, x, x, None, None, None, None, None
            def _apply_expert_post_block_tensor(self, **kwargs):
                return target.clone()

        model = types.SimpleNamespace(mot=Mot(), action_expert=Expert())
        observer_calls = []
        fake_module = types.ModuleType('fastwam.models.wan22.mot')
        fake_module.flash_attention = lambda **kwargs: kwargs['q']
        # Only the two first positions execute here, using the real make_step body.
        with patch.dict(sys.modules, {'fastwam.models.wan22.mot':fake_module}):
            loop = self.controls.Float32DeltaActionLoop.__new__(self.controls.Float32DeltaActionLoop)
            loop.model, loop.current_step = model, 2
            loop.observer = lambda *args: observer_calls.append(args)
            fresh = loop.make_step((False,))
            kwargs = dict(latents_action=after, timestep_action=None, context=None, context_mask=None,
                          video_cache_k=[after[:, :0]], video_cache_v=[after[:, :0]],
                          action_attention_mask=torch.ones(1, dtype=torch.bool), cache=[None])
            output, cache = fresh(**kwargs)
            self.assertTrue(torch.equal(output, target))
            self.assertEqual(cache[0].dtype, torch.float32)
            self.assertFalse(observer_calls[-1][-1])
            reused = loop.make_step((True,))
            kwargs['cache'] = cache
            output, cache2 = reused(**kwargs)
            self.assertTrue(torch.equal(output, target))
            self.assertTrue(observer_calls[-1][-1])
            self.assertIs(cache2[0], cache[0])
            self.assertTrue(torch.equal(after, torch.tensor([[[6.59375]]], dtype=torch.bfloat16)))


if __name__ == '__main__':
    unittest.main()
