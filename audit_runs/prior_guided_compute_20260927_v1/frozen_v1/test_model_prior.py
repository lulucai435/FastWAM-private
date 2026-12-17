"""Execute the actual model initialization block on CPU, without model weights.

These tests do not claim to exercise CUDA, compilation, VAE or Action-DiT.
The AST block is extracted from the working model, not a reimplementation.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from definitions import prior_initialization

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'one_pass_future_kv_20260924_v1/source_v1'
PARENT = Path(os.environ.get('PRIOR_COMPUTE_TEST_PARENT', str(PARENT)))
SOURCE = Path(os.environ.get('PRIOR_COMPUTE_TEST_SOURCE', str(ROOT / 'source_working')))
MODEL = 'src/fastwam/models/wan22/fastwam.py'


def initialization_code(path):
    tree = ast.parse(path.read_text())
    method, = [node for node in ast.walk(tree)
               if isinstance(node, ast.FunctionDef) and node.name == 'infer_action']
    start, = [i for i, node in enumerate(method.body)
              if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'action_shape']
    end, = [i for i, node in enumerate(method.body)
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'initial_flow_state']
    return compile(ast.Module(body=method.body[start:end+1], type_ignores=[]), str(path), 'exec')


class ModelPriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = initialization_code(SOURCE / MODEL)
        cls.parent = initialization_code(PARENT / MODEL)
        generator = torch.Generator().manual_seed(42)
        cls.noise = torch.randn((32, 7), generator=generator)
        cls.previous = torch.randn((32, 7), generator=generator)
        cls.prior = torch.zeros((32, 7))
        cls.prior[:16] = cls.previous[16:]
        cls.mask = torch.arange(32) < 16

    def run_block(self, code=None, **options):
        scope = dict(torch=torch, self=SimpleNamespace(action_expert=SimpleNamespace(action_dim=7)),
                     action_horizon=32, start_sigma=1., initial_noise=self.noise.clone(),
                     rand_device='cpu', seed=42, action_prior=None, action_prior_mask=None)
        scope.update(options)
        exec(self.current if code is None else code, scope)
        return scope['initial_flow_state'][0]

    def test_all_n_actual_model_block(self):
        for n in range(1, 11):
            actual = self.run_block(start_sigma=n/10, action_prior=self.prior,
                                    action_prior_mask=self.mask)
            expected = prior_initialization(self.previous.numpy(), self.noise.numpy(), n)
            np.testing.assert_array_equal(actual.numpy(), expected)
            torch.testing.assert_close(actual[16:], self.noise[16:], rtol=0, atol=0)

    def test_legacy_default_path_bitwise_unchanged(self):
        for n in range(1, 11):
            kwargs = dict(start_sigma=n/10, action_prior=self.previous)
            torch.testing.assert_close(self.run_block(**kwargs), self.run_block(self.parent, **kwargs),
                                       rtol=0, atol=0)
        torch.testing.assert_close(self.run_block(), self.run_block(self.parent), rtol=0, atol=0)

    def test_fresh_baseline_and_shared_seed(self):
        fresh = self.run_block(initial_noise=None)
        torch.testing.assert_close(fresh, self.noise, rtol=0, atol=0)
        torch.testing.assert_close(self.run_block(action_prior=self.prior, action_prior_mask=self.mask),
                                   fresh, rtol=0, atol=0)

    def test_false_positions_ignore_prior_values(self):
        changed = self.prior.clone()
        changed[16:] = 123456.
        for n in range(1, 11):
            kwargs = dict(start_sigma=n/10, action_prior_mask=self.mask)
            torch.testing.assert_close(self.run_block(action_prior=changed, **kwargs),
                                       self.run_block(action_prior=self.prior, **kwargs), rtol=0, atol=0)

    def test_mask_rejects_ambiguous_shapes_and_types(self):
        for mask in (torch.ones(32), torch.ones((32, 7), dtype=torch.bool),
                     torch.ones(16, dtype=torch.bool)):
            with self.assertRaises(ValueError):
                self.run_block(action_prior=self.prior, action_prior_mask=mask)
        with self.assertRaises(ValueError):
            self.run_block(action_prior_mask=self.mask)

    def test_parent_snapshot_and_copy_scope(self):
        manifest = json.loads((PARENT / 'SOURCE_MANIFEST.json').read_text())
        changed = []
        for record in manifest['files']:
            relative = record['path']
            original = (PARENT / relative).read_bytes()
            self.assertEqual(hashlib.sha256(original).hexdigest(), record['sha256'], relative)
            current = (SOURCE / relative).read_bytes()
            if current != original:
                changed.append(relative)
        self.assertEqual(changed, [MODEL])


if __name__ == '__main__':
    unittest.main()
