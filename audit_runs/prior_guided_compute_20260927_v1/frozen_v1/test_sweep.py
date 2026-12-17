"""CPU contract tests: actual initialization/sampler AST, synthetic denoiser.

No checkpoint, real observation encoder, GPU or compiler is tested here.
"""
import ast
import importlib.util
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from sweep import ObserveDenoise, run_state_sweep

ROOT = Path(__file__).resolve().parent
MODEL = Path(os.environ.get('PRIOR_COMPUTE_TEST_SOURCE', str(ROOT / 'source_working'))) / 'src/fastwam/models/wan22/fastwam.py'
SCHEDULER = MODEL.parent / 'schedulers/scheduler_continuous.py'
spec = importlib.util.spec_from_file_location('compute_test_scheduler', SCHEDULER)
scheduler_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scheduler_module)


def actual_blocks():
    tree = ast.parse(MODEL.read_text())
    method, = [node for node in ast.walk(tree)
               if isinstance(node, ast.FunctionDef) and node.name == 'infer_action']
    body = method.body

    def assignment_to(node, name):
        return isinstance(node, ast.Assign) and any(
            isinstance(child, ast.Name) and child.id == name for child in ast.walk(node.targets[0]))

    start, = [i for i, node in enumerate(body) if assignment_to(node, 'action_shape')]
    end, = [i for i, node in enumerate(body) if assignment_to(node, 'input_image')]
    sampling, = [i for i, node in enumerate(body) if assignment_to(node, 'infer_timesteps_action')]
    finish, = [i for i, node in enumerate(body) if isinstance(node, ast.Return)]
    compile_block = lambda nodes: compile(ast.Module(body=nodes, type_ignores=[]), str(MODEL), 'exec')
    return compile_block(body[start:end]), compile_block(body[sampling:finish])


INITIALIZE, SAMPLE = actual_blocks()


class SyntheticModel:
    def __init__(self, corrupt=None):
        self.device = 'cpu'
        self.torch_dtype = torch.bfloat16
        self.action_expert = type('ActionSpec', (), {'action_dim': 7})()
        self.infer_action_scheduler = scheduler_module.WanContinuousFlowMatchScheduler()
        self.infer_ns = []
        self.actual_calls = 0
        self.corrupt = corrupt

    def _denoise_action_with_video_cache(self, **kwargs):
        self.actual_calls += 1
        return kwargs['latents_action'] * .125 + .03

    def infer_action(self, **kwargs):
        self.infer_ns.append(kwargs['num_inference_steps'])
        scope = dict(torch=torch, self=self, action_prior=None, action_prior_mask=None,
            future_video_cache=None, pooled_video_features=None, selected_action_feature_layers=(),
            return_video_probe_cache=False, context=None, context_mask=None, video_cache_k=None,
            video_cache_v=None, action_attention_mask=None,
            denoise_action_with_video_cache=self._denoise_action_with_video_cache)
        scope.update(kwargs)
        if self.corrupt == 'whole_prior':
            scope['action_prior_mask'] = None
        exec(INITIALIZE, scope)
        if self.corrupt == 'wrong_first_latent':
            scope['latents_action'] = scope['latents_action'] + .1
        if self.corrupt == 'wrong_schedule':
            scope['sigma_shift'] = 1.
        exec(SAMPLE, scope)
        if self.corrupt == 'hidden_extra_call':
            self._denoise_action_with_video_cache(latents_action=scope['latents_action'],
                                                  timestep_action=torch.zeros(1))
        if self.corrupt == 'wrong_timestep_metadata':
            scope['result']['sampling']['timesteps'] += 1
        if self.corrupt == 'mutate_conditioning':
            kwargs['input_image'].add_(1)
        return scope['result']


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.epsilon = torch.randn((1, 32, 7), generator=torch.Generator().manual_seed(42))[0]
        self.previous = torch.arange(224).reshape(32, 7).float() / 100
        self.conditioning = dict(prompt='synthetic', input_image=torch.zeros((1, 3, 16, 16)),
                                 proprio=torch.zeros((1, 8)))

    def run_sweep(self, model=None, **overrides):
        args = dict(previous_action=self.previous, epsilon=self.epsilon,
                    conditioning=self.conditioning, sigma_shift=5., compiled=False)
        args.update(overrides)
        return run_state_sweep(SyntheticModel() if model is None else model, **args)

    def test_independent_runs_55_calls_actual_loop(self):
        model = SyntheticModel()
        result = self.run_sweep(model)
        self.assertEqual(model.infer_ns, list(range(1, 11)))
        self.assertEqual(model.actual_calls, 55)
        self.assertEqual(result['observed_nfe'], 55)
        self.assertEqual(result['actions'].shape, (10, 32, 7))
        self.assertEqual(result['errors'][-1], 0.)
        self.assertNotIn('_denoise_action_with_video_cache', vars(model))
        for n, trace in enumerate(result['traces'], 1):
            self.assertEqual(trace['observed_nfe'], n)
            t, delta = model.infer_action_scheduler.build_inference_schedule(
                n, 'cpu', torch.bfloat16, shift_override=5., start_sigma=n/10.)
            self.assertEqual(trace['timesteps'], t.float().tolist())
            self.assertEqual(trace['deltas'], delta.float().tolist())
        np.testing.assert_array_equal(result['initial_states'][-1], self.epsilon.numpy())
        np.testing.assert_array_equal(result['initial_states'][:, 16:],
                                      np.repeat(self.epsilon.numpy()[None, 16:], 10, axis=0))
        self.assertFalse(np.array_equal(result['first_network_inputs'][1], result['first_network_inputs'][3]))

    def test_linear_schedule_is_explicit_not_implicit(self):
        shifted = self.run_sweep()
        linear = self.run_sweep(sigma_shift=1.)
        self.assertNotEqual(shifted['traces'][9]['timesteps'], linear['traces'][9]['timesteps'])
        with self.assertRaises(ValueError):
            self.run_sweep(sigma_shift=2.)

    def test_contract_corruptions_rejected_and_wrapper_restored(self):
        for mode in ('whole_prior', 'wrong_first_latent', 'hidden_extra_call',
                     'wrong_timestep_metadata', 'wrong_schedule', 'mutate_conditioning'):
            model = SyntheticModel(mode)
            with self.subTest(mode=mode), self.assertRaises(AssertionError):
                self.run_sweep(model)
            self.assertNotIn('_denoise_action_with_video_cache', vars(model))

    def test_no_sampler_overrides_through_conditioning(self):
        for name, value in [('num_inference_steps', 2), ('future_video_noise', torch.zeros(1)),
                            ('action_prior_mask', torch.ones(32, dtype=torch.bool))]:
            with self.assertRaises(ValueError):
                self.run_sweep(conditioning=dict(self.conditioning, **{name: value}))

    def test_wrong_noise_rejected(self):
        with self.assertRaises(AssertionError):
            self.run_sweep(epsilon=torch.zeros((32, 7)))

    def test_compiled_observer_requires_warmup_and_restores_instance_attribute(self):
        model = SyntheticModel()
        with self.assertRaises(ValueError):
            ObserveDenoise(model, compiled=True)
        sentinel = model._denoise_action_with_video_cache
        model._denoise_action_with_video_cache_compiled = sentinel
        with self.assertRaises(RuntimeError):
            with ObserveDenoise(model, compiled=True) as observer:
                model._denoise_action_with_video_cache_compiled(
                    latents_action=torch.zeros((1, 32, 7)), timestep_action=torch.ones(1))
                self.assertEqual(len(observer.timesteps), 1)
                raise RuntimeError('synthetic failure')
        self.assertIs(model._denoise_action_with_video_cache_compiled, sentinel)


if __name__ == '__main__':
    unittest.main()
