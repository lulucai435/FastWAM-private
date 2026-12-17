"""Stable compiled action prefix with a separately callable interaction probe."""
import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "action_residual_acs_20261019_v1"
SEGMENTS_SOURCE = ROOT.parent / "global_dynamic_cache_20261025_v1/online_runtime.py"
_spec = importlib.util.spec_from_file_location("_world_action_probe_frozen_segments_v2", SEGMENTS_SOURCE)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

PROBE_LAYER, QUERY_TOKENS, ACTION_TOKENS = 2, 8, 32
FEATURE_COUNT = 18


def interaction_features(i0, i1, gate1, residual1, weight_fp32):
    """Return RMS diagnostics from a rectangular attention-to-hidden projection."""
    assert i0.shape == i1.shape and i1.ndim == 3 and i1.shape[1] == QUERY_TOKENS
    delta = F.linear(i1.float() - i0.float(), weight_fp32, bias=None)
    assert gate1.ndim == 3 and gate1.shape[1] in (1, QUERY_TOKENS)
    assert delta.shape == residual1.shape and gate1.shape[-1] == delta.shape[-1]
    delta = delta * gate1.float()
    residual = residual1.float()
    return torch.cat((delta.square().mean().sqrt().reshape(1),
                      residual.square().mean().sqrt().reshape(1),
                      delta.square().mean((0, 2)).sqrt(),
                      residual.square().mean((0, 2)).sqrt()))


class InteractionSegments(_base.Segments):
    """The prefix has one fixed graph; the optional-use probe consumes its payload later."""
    def __init__(self, model, compiled=False):
        assert model.mot.num_layers == 30
        self.projection_weight_fp32 = model.action_expert.blocks[PROBE_LAYER].self_attn.o.weight.detach().float().clone()
        super().__init__(model, compiled=compiled)
        self.probe_fn = self.compile(interaction_features)

    def _prefix_segment(self, end):
        mot, expert = self.model.mot, self.model.action_expert
        from fastwam.models.wan22.mot import flash_attention
        def run(x, t_mod, ctx, ctx_mask, freqs, vk, vv, mask, cache):
            updated = list(cache)
            capture = (None,) * 11
            for layer in range(end):
                before = x
                block = expert.blocks[layer]
                q, k, v, residual_x, gate, shift, scale, mgate, _ = mot._build_expert_attention_io(
                    expert=expert, block=block, x=x, freqs=freqs, t_mod=t_mod)
                mixed = flash_attention(q=q, k=torch.cat([vk[layer], k], 1), v=torch.cat([vv[layer], v], 1),
                    num_heads=mot.num_heads, ctx_mask=mask.to(device=q.device))
                x = mot._apply_expert_post_block_tensor(block=block, residual_x=residual_x,
                    mixed_attn_out=mixed, gate_msa=gate, shift_mlp=shift, scale_mlp=scale,
                    gate_mlp=mgate, context=ctx, context_mask=ctx_mask)
                updated[layer] = x - before
                if layer == PROBE_LAYER:
                    world_tokens = vk[layer].shape[1]
                    action_mask = mask[..., :QUERY_TOKENS, world_tokens:world_tokens + ACTION_TOKENS]
                    capture = (q[:, :QUERY_TOKENS], k, v, mixed[:, :QUERY_TOKENS],
                               None, None, None, None, gate[:, :QUERY_TOKENS],
                               (x - before)[:, :QUERY_TOKENS], action_mask)
            return x, tuple(updated), capture
        return run

    def make_first(self):
        expert = self.model.action_expert
        segment = self._prefix_segment(30)
        def first(latents, context, context_mask, vk, vv, mask, timestep):
            x, _t, tm, ctx, cm, freqs = expert.prepare(action_tokens=latents, timestep=timestep,
                context=context, context_mask=context_mask)
            x, cache, cap = segment(x, tm, ctx, cm, freqs, vk, vv, mask, (x,) * 30)
            return expert.post(x), cache, cap
        return first

    def make_second(self):
        expert = self.model.action_expert
        segment = self._prefix_segment(3)
        def second(latents, context, context_mask, vk, vv, mask, timestep, cache):
            x, _t, tm, ctx, cm, freqs = expert.prepare(action_tokens=latents, timestep=timestep,
                context=context, context_mask=context_mask)
            x, cache, cap = segment(x, tm, ctx, cm, freqs, vk, vv, mask, cache)
            return x, tm, ctx, cm, freqs, cache, cap
        return second

    def main_prefix(self, latents, context, context_mask, vk, vv, mask, ts, ds):
        t0 = ts[0].unsqueeze(0).to(dtype=latents.dtype, device=self.model.device)
        pred, cache, cap0 = self.first(latents, context, context_mask, vk, vv, mask, t0)
        latents = self.model.infer_action_scheduler.step(pred, ds[0], latents)
        t1 = ts[1].unsqueeze(0).to(dtype=latents.dtype, device=self.model.device)
        x, tm, ctx, cm, freqs, cache, cap1 = self.second(latents, context, context_mask, vk, vv, mask, t1, cache)
        payload = (cap0[0], cap0[1], cap0[2], cap0[3], cap1[0], cap1[1], cap1[2], cap1[3],
                   cap1[8], cap1[9], cap1[10])
        return latents, x, tm, ctx, cm, freqs, cache, payload

    prefix = main_prefix

    def probe_features(self, payload):
        assert len(payload) == 11
        q0, k0, v0, joint0, q1, k1, v1, joint1, gate1, residual1, mask = payload
        from fastwam.models.wan22.mot import flash_attention
        def action_only(q, k, v, am):
            return flash_attention(q=q, k=k, v=v, num_heads=self.model.mot.num_heads, ctx_mask=am)
        # Keep two action-only attention calls outside main_prefix's compiled graph.
        i0 = joint0.float() - action_only(q0, k0, v0, mask).float()
        i1 = joint1.float() - action_only(q1, k1, v1, mask).float()
        return self.probe_fn(i0, i1, gate1, residual1, self.projection_weight_fp32)
