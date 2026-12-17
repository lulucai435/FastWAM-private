"""CPU toy execution of real split/ACS code; no model checkpoint or GPU needed."""
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "action_residual_acs_20261019_v1"
sys.path.insert(0, str(BASE))
import probe_runtime as probe
import runtime
from legacy_runtime import tensors


def cpu_flash(q, k, v, num_heads, ctx_mask):
    shape = q.shape
    split = lambda value: value.reshape(value.shape[0], value.shape[1], num_heads, -1).transpose(1, 2)
    result = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=ctx_mask)
    return result.transpose(1, 2).reshape(shape)


def fixture(record=False):
    class Block(torch.nn.Module):
        def __init__(self, index):
            super().__init__()
            self.index = index
            self.self_attn = torch.nn.Module()
            # Real model also has attention width != action hidden width.
            self.self_attn.o = torch.nn.Linear(28, 14, bias=True, dtype=torch.bfloat16)
            with torch.no_grad():
                self.self_attn.o.weight.copy_(torch.cat((torch.eye(14, dtype=torch.bfloat16) * .4,
                                                        torch.eye(14, dtype=torch.bfloat16) * .2), dim=1))
                self.self_attn.o.bias.fill_(.15)

    class Expert:
        def __init__(self):
            self.blocks = torch.nn.ModuleList([Block(i) for i in range(30)])

        def prepare(self, action_tokens, timestep, context, context_mask):
            return action_tokens, timestep, timestep, context, context_mask, context

        def post(self, x):
            return x * .05

    class Mot:
        num_layers, num_heads = 30, 2

        def _build_expert_attention_io(self, x, block, t_mod, **kwargs):
            if record:
                builds.append(block.index)
            wide = torch.cat((x, x * .5), dim=-1)
            q = wide + t_mod.reshape(1, 1, 1) * .0001
            k, v = wide * .5, wide * .7 + block.index * .001
            gate = torch.ones((1, 1, 14), dtype=x.dtype) * (t_mod.reshape(1, 1, 1) * .00002)
            return q, k, v, x, gate, x, x, x, False

        def _apply_expert_post_block_tensor(self, block, residual_x, mixed_attn_out, gate_msa, **kwargs):
            return residual_x + gate_msa * block.self_attn.o(mixed_attn_out)

    class Scheduler:
        def step(self, pred, delta, latents):
            return latents - pred * delta

    builds = []
    model = types.SimpleNamespace(action_expert=Expert(), mot=Mot(),
        infer_action_scheduler=Scheduler(), device=torch.device("cpu"))
    latents = torch.linspace(-1., 1., 32 * 14).reshape(1, 32, 14).to(torch.bfloat16)
    context = torch.zeros(1, 2, 14, dtype=torch.bfloat16)
    context_mask = torch.ones(1, 2, dtype=torch.bool)
    vk = [torch.linspace(-.7, .8, 5 * 28).reshape(1, 5, 28).to(torch.bfloat16) + i * .002 for i in range(30)]
    vv = [value * .9 + .1 for value in vk]
    # Nontrivial action partition proves we preserve the mask and all 32 keys.
    mask = torch.ones(32, 37, dtype=torch.bool)
    mask[::2, 5::3] = False
    args = (latents, context, context_mask, vk, vv, mask,
            torch.linspace(1000., 100., 10).to(torch.bfloat16),
            torch.full((10,), .1, dtype=torch.bfloat16))
    return model, args, builds


class ProbeRuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        bank = json.loads((ROOT.parent / "dynamic_budget_value_20261103_v1/SCHEDULES.json").read_text())
        cls.arms = {row["name"]: row for row in bank["arms"]}

    def patched_flash(self, recorder=None):
        module = types.ModuleType("fastwam.models.wan22.mot")
        if recorder is None:
            module.flash_attention = cpu_flash
        else:
            def recorded(**kwargs):
                result = cpu_flash(**kwargs)
                recorder.append((kwargs, result.detach().clone()))
                return result
            module.flash_attention = recorded
        return patch.dict(sys.modules, {module.__name__: module})

    def test_probe_on_off_preserve_original_prefix_and_fixed_suffix(self):
        model, args, builds = fixture(record=True)
        initial = args[0].clone()
        with self.patched_flash(), torch.no_grad():
            enabled = probe.InteractionSegments(model)
            disabled = probe.InteractionSegments(model, probe_enabled=False)
            frozen = probe._base.Segments(model, compiled=False)
            p_on = enabled.prefix(*args)
            self.assertEqual(builds, list(range(30)) + [0, 1, 2])
            p_off, p_original = disabled.prefix(*args), frozen.prefix(*args)
            self.assertEqual(len(p_on), 8)
            self.assertEqual(p_on[-1].shape, (18,))
            self.assertEqual(p_on[-1].dtype, torch.float32)
            self.assertTrue(torch.isfinite(p_on[-1]).all())
            self.assertGreater(float(p_on[-1][0]), 0.)
            self.assertTrue(torch.equal(p_off[-1], torch.zeros(18)))
            for on, off, original in zip(tensors(p_on[:-1]), tensors(p_off[:-1]), tensors(p_original[:-1])):
                self.assertTrue(torch.equal(on, off))
                self.assertTrue(torch.equal(on, original))
            for name in ("exchange1", "global50"):
                mask = self.arms[name]["mask"]
                before = len(builds)
                split = enabled.suffix(mask)(p_on[:-1], *args[1:])
                observed = list(range(30)) + [0, 1, 2] + builds[before:]
                expected = [layer for row in mask for layer, skip in enumerate(row) if not skip]
                self.assertEqual(observed, expected)
                self.assertEqual(len(observed), self.arms[name]["calls"])
                fixed = runtime.ActionLoop(model, mask=mask)(*args)
                off = disabled.suffix(mask)(p_off[:-1], *args[1:])
                self.assertTrue(torch.equal(split, fixed))
                self.assertTrue(torch.equal(split, off))
            self.assertTrue(torch.equal(args[0], initial))

    def test_probe_uses_native_joint_eight_queries_and_full_action_keys(self):
        model, args, _ = fixture()
        recorded = []
        with self.patched_flash(recorded), torch.no_grad():
            segment = probe.InteractionSegments(model)
            prefix = segment.prefix(*args)
        self.assertEqual(len(recorded), 35)  # 33 native attentions + two probes.
        probe_indices = [i for i, (kw, _) in enumerate(recorded) if kw["q"].shape[1] == 8]
        self.assertEqual(len(probe_indices), 2)
        influences = []
        for index in probe_indices:
            kw, action_only = recorded[index]
            joint_kw, native_joint = recorded[index - 1]
            self.assertEqual(kw["k"].shape[1], 32)
            self.assertEqual(kw["v"].shape[1], 32)
            self.assertTrue(torch.equal(kw["q"], joint_kw["q"][:, :8]))
            self.assertTrue(torch.equal(kw["ctx_mask"], args[5][:8, 5:]))
            self.assertTrue(torch.equal(kw["k"], joint_kw["k"][:, 5:]))
            influences.append(native_joint[:, :8].float() - action_only.float())
        gate1 = torch.ones((1, 1, 14), dtype=torch.bfloat16) * (args[6][1].reshape(1, 1, 1) * .00002)
        residual1 = prefix[6][2][:, :8]
        expected = probe.interaction_features(*influences, gate1, residual1,
                                               segment.projection_weight_fp32)
        torch.testing.assert_close(prefix[-1], expected, rtol=0, atol=0)

    def test_projection_excludes_bias_and_uses_only_gate1(self):
        i0 = torch.ones(1, 8, 14)
        i1 = i0 * 3
        gate1 = torch.ones(1, 8, 14) * .5
        residual = torch.ones(1, 8, 14) * 4
        weight = torch.eye(14) * 2
        features = probe.interaction_features(i0, i1, gate1, residual, weight)
        torch.testing.assert_close(features, torch.tensor([2., 4.] + [2.] * 8 + [4.] * 8), rtol=0, atol=0)
        model, _, _ = fixture()
        with self.patched_flash():
            segment = probe.InteractionSegments(model)
        self.assertEqual(segment.projection_weight_fp32.dtype, torch.float32)
        self.assertNotEqual(segment.projection_weight_fp32.data_ptr(), model.action_expert.blocks[2].self_attn.o.weight.data_ptr())

    def test_attention_width_is_projected_before_residual_scale_comparison(self):
        i0, i1 = torch.ones(1, 8, 28), torch.ones(1, 8, 28) * 3
        weight = torch.cat((torch.eye(14), torch.eye(14)), dim=1)
        gate = torch.full((1, 1, 14), .5)
        residual = torch.full((1, 8, 14), 4.)
        features = probe.interaction_features(i0, i1, gate, residual, weight)
        torch.testing.assert_close(features, torch.tensor([2., 4.] + [2.] * 8 + [4.] * 8), rtol=0, atol=0)

    def test_fullgraph_trace_and_a_b_a_do_not_keep_probe_state(self):
        model, args, _ = fixture()
        with self.patched_flash(), torch.no_grad():
            segment = probe.InteractionSegments(model)
            compiled_prefix = torch.compile(segment.prefix, backend="eager", fullgraph=True)
            a = tuple(value.detach().clone() for value in compiled_prefix(*args)[-1:])
            changed = (args[0] + .25, *args[1:])
            b = compiled_prefix(*changed)[-1].clone()
            again = compiled_prefix(*args)[-1]
            self.assertTrue(torch.equal(a[0], again))
            self.assertFalse(torch.equal(a[0], b))
            eager = segment.prefix(*args)
            self.assertTrue(torch.equal(eager[-1], again))


if __name__ == "__main__":
    unittest.main()
