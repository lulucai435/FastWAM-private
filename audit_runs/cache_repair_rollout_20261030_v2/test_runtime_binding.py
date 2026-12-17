"""Exercise real AST adapter binding through install without requiring a GPU.

Only hardware/model execution is replaced. Both the archived and repaired install
functions call the unchanged legacy_runtime.adapt_infer on a real bound method.
These tests cover Python binding and runner routing, not CUDA numerical behavior.
"""
import contextlib
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
import torch._dynamo.config as dynamo_config

import run_common as common
import sr_adapter as repaired


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


legacy = load_module('binding_test_legacy', common.BASE / 'legacy_runtime.py')
video_policy = load_module('binding_test_video_policy',
                           common.BASE.parent / 'video_refresh_20261021_v1/video_policy.py')
archived = load_module('binding_test_archived',
                       Path(__file__).resolve().parent.parent /
                       'cache_repair_rollout_20261029_v1/sr_adapter.py')


class CPUModel:
    torch_dtype = torch.bfloat16

    def __init__(self):
        self.events = []
        self.fail_next_eager = False
        self.mot = types.SimpleNamespace(prefill_video_cache_tensor=self.prefill)

    def prefill(self):
        self.events.append('video')
        return torch.zeros(1), torch.zeros(1)

    def encode_prompt(self, prompt):
        self.events.append('text')
        return torch.tensor([len(prompt)], dtype=torch.float32)

    @torch.inference_mode()
    def infer_action(self, prompt, action_horizon=32, num_inference_steps=10,
                     sigma_shift=5., compile_action_infer=False, action_prior=None,
                     start_sigma=1., seed=42, future_video_noise=None):
        # Match the variable contract of the real, unmodified AST transformer.
        latents_action = torch.full((action_horizon, 14), float(len(prompt)))
        context = self.encode_prompt(prompt)
        context_mask = torch.ones(1)
        video_cache_k, video_cache_v = self.mot.prefill_video_cache_tensor()
        action_attention_mask = torch.ones(1)
        infer_timesteps_action = torch.arange(num_inference_steps)
        infer_deltas_action = torch.ones(num_inference_steps)
        schedule = range(num_inference_steps)
        for step in schedule:
            raise AssertionError('The real adapt_infer must replace this loop')
        return {'action': latents_action}


class CPUActionLoop:
    def __init__(self, model, mask=None, compiled=False, observer=None):
        self.model, self.mask = model, mask
        self.compiled, self.observer = compiled, observer
        self.calls = 0

    def __call__(self, latents, context, context_mask, vk, vv, mask, ts, ds):
        self.calls += 1
        self.model.events.append('compiled' if self.compiled else 'eager')
        if not self.compiled and self.model.fail_next_eager:
            self.model.fail_next_eager = False
            raise RuntimeError('Injected eager failure')
        if self.observer is not None:
            for step, row in enumerate(self.mask):
                for layer, skip in enumerate(row):
                    self.observer(step, layer, None, None, None, skip)
        return latents + 1


class CPUGraphLoop:
    def __init__(self, loop):
        self.loop = loop
        self.allow_capture = True
        self.calls = 0
        loop.model.cpu_graph = self

    def __call__(self, *args):
        self.calls += 1
        return self.loop(*args)


class CPUPrefill:
    def __init__(self, function):
        self.function = function
        self.graph = types.SimpleNamespace(allow_capture=True)

    def __call__(self, *args, **kwargs):
        return self.function(*args, **kwargs)


@contextlib.contextmanager
def installed(adapter, method):
    """Install the actual wrapper; replace only GPU/large-model dependencies."""
    runtime = types.ModuleType('runtime')
    runtime.ActionLoop, runtime.GraphLoop = CPUActionLoop, CPUGraphLoop
    runtime.adapt_infer = Mock(wraps=legacy.adapt_infer)
    video = types.ModuleType('video_policy')
    video.PrefillGraph, video.PromptCache = CPUPrefill, video_policy.PromptCache
    model_io = types.ModuleType('model_io')
    model_io.counters = lambda: {'compiled': 0}
    with tempfile.TemporaryDirectory(prefix='repair-binding-') as temporary, contextlib.ExitStack() as stack:
        root = Path(temporary)
        out = root / 'run'
        (out / 'episodes').mkdir(parents=True)
        common.write(root / 'MANIFEST.json', {'cpu_binding_test': True})
        stack.enter_context(patch.object(adapter, 'ROOT', root))
        stack.enter_context(patch.dict(os.environ, SR_METHOD=method, SR_OUTPUT=str(out)))
        stack.enter_context(patch.dict(sys.modules, runtime=runtime, video_policy=video, model_io=model_io))
        stack.enter_context(patch.object(torch.cuda, 'device_count', return_value=1))
        stack.enter_context(patch.object(torch.cuda, 'get_device_name', return_value='CPU test H100 stub'))
        stack.enter_context(patch.object(torch.cuda, 'synchronize'))
        stack.enter_context(patch.object(torch.backends.cudnn, 'version', return_value=90701))
        stack.enter_context(patch.object(torch, 'set_num_threads'))
        # Torch uses descriptor/config attributes: restore with setattr, not the
        # delattr cleanup performed by mock.patch for non-dict attributes.
        for owner, name in [(torch.backends.cuda.matmul, 'allow_tf32'),
                            (torch.backends.cudnn, 'allow_tf32'),
                            (dynamo_config, 'cache_size_limit'),
                            (dynamo_config, 'accumulated_cache_size_limit')]:
            stack.callback(setattr, owner, name, getattr(owner, name))
        stack.enter_context(patch.object(adapter.subprocess, 'check_output', return_value='CPU test stub'))
        policy = types.SimpleNamespace(model=CPUModel(), action_horizon=32,
                                       num_inference_steps=10, replan_steps=8,
                                       sigma_shift=5., seed=42, planning_calls=0,
                                       _sr_episode=0)
        adapter.install(policy)
        yield policy, runtime.adapt_infer, out


class RuntimeBindingTests(unittest.TestCase):
    def test_archived_install_reproduces_actual_first_call_failure(self):
        with installed(archived, 'restore1_cg') as (policy, adapt, out):
            self.assertEqual(adapt.call_count, 1)
            with self.assertRaisesRegex(AttributeError, "has no attribute '__func__'"):
                policy.model.infer_action(prompt='first prompt')
            self.assertEqual(adapt.call_count, 2)
            self.assertEqual(policy._sr_plans, [])
            self.assertFalse(list(out.glob('runtime/*/gate_*.json')))

    def test_fixed_install_first_repeated_and_new_prompt_use_correct_runner(self):
        for method in common.METHODS:
            with self.subTest(method=method), installed(repaired, method) as (policy, adapt, out):
                model = policy.model
                self.assertEqual(adapt.call_count, 2)
                self.assertIs(model._audit_runner, model.cpu_graph)
                first = model.infer_action(prompt='first prompt')['action']
                self.assertIs(model._audit_runner, model.cpu_graph)
                self.assertEqual(model.events.count('eager'), 1)
                self.assertEqual(model.cpu_graph.calls, 3)
                policy.planning_calls += 1
                repeated = model.infer_action(prompt='first prompt')['action']
                self.assertTrue(torch.equal(first, repeated))
                self.assertEqual(model.events.count('eager'), 1)
                self.assertEqual(model.cpu_graph.calls, 4)
                policy.planning_calls += 1
                different = model.infer_action(prompt='a different prompt')['action']
                self.assertFalse(torch.equal(first, different))
                self.assertEqual(model.events.count('eager'), 2)
                self.assertEqual(model.cpu_graph.calls, 7)
                self.assertEqual(model.events.count('video'), 9)
                self.assertEqual(model.events.count('text'), 2)
                self.assertEqual(model.encode_prompt.calls, 2)
                self.assertIs(model._audit_runner, model.cpu_graph)
                self.assertEqual(adapt.call_count, 2, 'Never adapt after installing the wrapper')
                self.assertFalse(model.cpu_graph.allow_capture)
                self.assertFalse(model.mot.prefill_video_cache_tensor.graph.allow_capture)
                plans = policy._sr_plans
                self.assertEqual(len(plans), 3)
                self.assertGreater(plans[0]['warmup_ms'], 0)
                self.assertEqual(plans[1]['warmup_ms'], 0)
                self.assertGreater(plans[2]['warmup_ms'], 0)
                self.assertEqual(plans[0]['warmup_gate_path'], plans[1]['warmup_gate_path'])
                self.assertNotEqual(plans[0]['warmup_gate_path'], plans[2]['warmup_gate_path'])
                for plan in plans:
                    gate = common.read(plan['warmup_gate_path'])
                    self.assertEqual(plan['warmup_gate_sha256'], common.sha(plan['warmup_gate_path']))
                    self.assertTrue(gate['passed'])
                    self.assertEqual(gate['actual_eager_calls'], common.CALLS[method])
                    self.assertEqual(gate['eager_observed_positions'], 300)
                    self.assertEqual(gate['compiled_eager']['rmse_all32'], 0)
                    self.assertEqual(gate['compiled_eager']['rmse_first8'], 0)
                    self.assertEqual(gate['compiled_eager']['max_abs'], 0)
                trace = [json.loads(line) for line in (out / 'episodes/0000.plans.jsonl').read_text().splitlines()]
                self.assertEqual(trace, plans)

    def test_eager_exception_restores_cg_and_same_prompt_can_retry(self):
        with installed(repaired, 'restore1_cg') as (policy, adapt, out):
            model = policy.model
            model.fail_next_eager = True
            with self.assertRaisesRegex(RuntimeError, 'Injected eager failure'):
                model.infer_action(prompt='first prompt')
            self.assertIs(model._audit_runner, model.cpu_graph)
            self.assertEqual(policy._sr_plans, [])
            self.assertEqual(model.cpu_graph.calls, 0)
            self.assertFalse(list(out.glob('runtime/*/gate_*.json')))
            model.infer_action(prompt='first prompt')
            self.assertIs(model._audit_runner, model.cpu_graph)
            self.assertEqual(model.cpu_graph.calls, 3)
            self.assertEqual(adapt.call_count, 2)
            gate = common.read(policy._sr_plans[-1]['warmup_gate_path'])
            self.assertEqual(gate['actual_eager_calls'], 139)
            self.assertEqual(gate['eager_observed_positions'], 300)


if __name__ == '__main__':
    unittest.main(verbosity=2)
