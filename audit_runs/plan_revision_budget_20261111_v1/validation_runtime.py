"""One causal prefix for deployed interaction and capacity-matched controls.

The first seven outputs are the frozen suffix continuation. Two additional
payloads contain only values available after the same 33 fresh block calls.
All readouts are separate from the shared prefix and never modify it.
"""
import importlib.util
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


probe_v2 = _load('_value_validation_probe_v2',
                 AUDITS / 'world_action_value_probe_20261108_v2/probe_runtime.py')
# The frozen file loads its base through importlib without registration. Make
# its pure metric function importable to Dynamo when the control graph inlines it.
sys.modules[probe_v2._base.__name__] = probe_v2._base
feature_source = _load('_value_validation_feature_source',
                       AUDITS / 'dynamic_budget_value_20261103_v1/runtime_features.py')

PROBE_LAYER = probe_v2.PROBE_LAYER
QUERY_TOKENS = probe_v2.QUERY_TOKENS
ACTION_TOKENS = probe_v2.ACTION_TOKENS


def control_readout(baseline_payload, world_v_layer2, world_visibility):
    """Return unchanged historical controls plus two raw scalar controls.

    world_visibility is a boolean vector over world tokens, already converted
    from the attention mask by the caller. An empty visible set produces NaN,
    which the collection finite-value gate must reject, rather than inventing
    a world-strength observation. No action query enters this control.
    """
    h0, r0, h1, r1, clean0 = baseline_payload
    prefix19 = probe_v2._base.metric_tensor(h0, r0, h1, r1)
    motion8 = feature_source.coarse_motion(clean0)
    before, after = r0[PROBE_LAYER][:, :QUERY_TOKENS].float(), r1[PROBE_LAYER][:, :QUERY_TOKENS].float()
    residual_raw = torch.stack(((after - before).square().mean().sqrt(),
                                after.square().mean().sqrt()))
    assert world_v_layer2.ndim == 3
    assert world_visibility.dtype == torch.bool and world_visibility.ndim == 1
    assert world_visibility.shape[0] == world_v_layer2.shape[1]
    world = world_v_layer2.float()
    squared = torch.where(world_visibility[None, :, None], world.square(), 0.)
    count = world_visibility.sum().float() * world.shape[0] * world.shape[2]
    strength = (squared.sum() / count).sqrt()
    world_raw = torch.stack((strength, strength.new_ones(())))
    return prefix19, motion8, residual_raw, world_raw


class ValidationSegments(probe_v2.InteractionSegments):
    """The same prefix object supplies low/high/full and every feature arm."""
    def __init__(self, model, compiled=False):
        super().__init__(model, compiled=compiled)
        self.control_fn = self.compile(control_readout)

    def _prefix_segment(self, end):
        assert end in (3, 30)
        mot, expert = self.model.mot, self.model.action_expert
        from fastwam.models.wan22.mot import flash_attention

        def run(x, t_mod, ctx, ctx_mask, freqs, vk, vv, mask, cache):
            updated, hidden, residuals = list(cache), [], []
            capture = (None,) * 7
            for layer in range(end):
                before = x
                block = expert.blocks[layer]
                q, k, v, residual_x, gate, shift, scale, mgate, _ = mot._build_expert_attention_io(
                    expert=expert, block=block, x=x, freqs=freqs, t_mod=t_mod)
                mixed = flash_attention(q=q, k=torch.cat([vk[layer], k], 1),
                    v=torch.cat([vv[layer], v], 1), num_heads=mot.num_heads,
                    ctx_mask=mask.to(device=q.device))
                x = mot._apply_expert_post_block_tensor(block=block, residual_x=residual_x,
                    mixed_attn_out=mixed, gate_msa=gate, shift_mlp=shift,
                    scale_mlp=scale, gate_mlp=mgate, context=ctx, context_mask=ctx_mask)
                residual = x - before
                updated[layer] = residual
                if layer < 3:
                    hidden.append(x)
                    residuals.append(residual)
                if layer == PROBE_LAYER:
                    world_tokens = vk[layer].shape[1]
                    action_mask = mask[..., :QUERY_TOKENS, world_tokens:world_tokens + ACTION_TOKENS]
                    capture = (q[:, :QUERY_TOKENS], k, v, mixed[:, :QUERY_TOKENS],
                               gate[:, :QUERY_TOKENS], residual[:, :QUERY_TOKENS], action_mask)
            return x, tuple(updated), capture, tuple(hidden), tuple(residuals)
        return run

    def make_first(self):
        expert = self.model.action_expert
        segment = self._prefix_segment(30)

        def first(latents, context, context_mask, vk, vv, mask, timestep):
            x, _t, tm, ctx, cm, freqs = expert.prepare(action_tokens=latents,
                timestep=timestep, context=context, context_mask=context_mask)
            x, cache, cap, h, r = segment(x, tm, ctx, cm, freqs, vk, vv, mask, (x,) * 30)
            return expert.post(x), cache, cap, h, r
        return first

    def make_second(self):
        expert = self.model.action_expert
        segment = self._prefix_segment(3)

        def second(latents, context, context_mask, vk, vv, mask, timestep, cache):
            x, _t, tm, ctx, cm, freqs = expert.prepare(action_tokens=latents,
                timestep=timestep, context=context, context_mask=context_mask)
            x, cache, cap, h, r = segment(x, tm, ctx, cm, freqs, vk, vv, mask, cache)
            return x, tm, ctx, cm, freqs, cache, cap, h, r
        return second

    def main_prefix(self, latents, context, context_mask, vk, vv, mask, ts, ds):
        t0 = ts[0].unsqueeze(0).to(dtype=latents.dtype, device=self.model.device)
        pred0, cache, cap0, h0, r0 = self.first(latents, context, context_mask, vk, vv, mask, t0)
        clean0 = latents.float() - ts[0].float() / float(
            self.model.infer_action_scheduler.num_train_timesteps) * pred0.float()
        latents = self.model.infer_action_scheduler.step(pred0, ds[0], latents)
        t1 = ts[1].unsqueeze(0).to(dtype=latents.dtype, device=self.model.device)
        x, tm, ctx, cm, freqs, cache, cap1, h1, r1 = self.second(
            latents, context, context_mask, vk, vv, mask, t1, cache)
        payload = (*cap0[:4], *cap1[:4], *cap1[4:])
        baseline_payload = (h0, r0, h1, r1, clean0)
        return latents, x, tm, ctx, cm, freqs, cache, payload, baseline_payload

    prefix = main_prefix

    def control_features(self, baseline_payload, world_v_layer2, world_visibility):
        return self.control_fn(baseline_payload, world_v_layer2, world_visibility)
