"""ACS 公共前缀内的旁路世界—动作交互探针；不包含选择器或跨调用状态。

prefix returns the original seven continuation items plus float32 features[18]:
  0: RMS(G1 * Wo_no_bias(I1 - I0)) over the first eight action queries;
  1: RMS of the actual step1/layer2 block residual over those eight queries;
  2:10 / 10:18: corresponding per-token RMS diagnostics.
I_s uses the native joint attention output minus one extra action-only attention,
with eight queries and all 32 action keys. No whole block or QKV is recomputed.
"""
import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F
import runtime


ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "action_residual_acs_20261019_v1"
SEGMENTS_SOURCE = ROOT.parent / "global_dynamic_cache_20261025_v1/online_runtime.py"
assert Path(runtime.__file__).resolve() == BASE / "runtime.py", runtime.__file__
_spec = importlib.util.spec_from_file_location("_world_action_probe_frozen_segments", SEGMENTS_SOURCE)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

PROBE_LAYER = 2
QUERY_TOKENS = 8
ACTION_TOKENS = 32
FEATURE_NAMES = (
    "numerator_rms_first8",
    "actual_block_residual_rms_first8",
    *(f"numerator_rms_token{i}" for i in range(QUERY_TOKENS)),
    *(f"actual_block_residual_rms_token{i}" for i in range(QUERY_TOKENS)),
)
FEATURE_COUNT = len(FEATURE_NAMES)


def interaction_features(influence0, influence1, gate1, residual1, projection_weight_fp32):
    """固定 G1 作用于差，去除 Wo bias；不拟合 epsilon 或计算最终策略。"""
    assert influence0.shape == influence1.shape
    assert influence1.ndim == 3 and influence1.shape[1] == QUERY_TOKENS
    assert gate1.ndim == 3 and gate1.shape[1] in (1, QUERY_TOKENS)
    delta = F.linear(influence1.float() - influence0.float(), projection_weight_fp32, bias=None)
    # MoT attention width (24*128=3072) differs from action hidden width (1024).
    assert residual1.shape == delta.shape
    assert gate1.shape[-1] == delta.shape[-1]
    delta = delta * gate1.float()
    residual = residual1.float()
    numerator = delta.square().mean().sqrt().reshape(1)
    denominator = residual.square().mean().sqrt().reshape(1)
    token_numerator = delta.square().mean(dim=(0, 2)).sqrt()
    token_denominator = residual.square().mean(dim=(0, 2)).sqrt()
    return torch.cat((numerator, denominator, token_numerator, token_denominator))


class InteractionSegments(_base.Segments):
    """固定两处 probe 的分段运行器；调用期间不写 Python observer/历史状态。

    ``compiled=True`` retains the frozen per-segment fullgraph compile strategy.
    The caller can wrap ``prefix`` and each ``suffix(mask)`` in GraphLoop.
    ``probe_enabled=False`` preserves the same continuation and feature shape,
    but performs no additional attention/projection and returns zero features.
    """

    def __init__(self, model, compiled=False, probe_enabled=True):
        assert model.mot.num_layers == 30
        self.probe_enabled = bool(probe_enabled)
        # One owned FP32 snapshot, outside inference/capture. Bias is never used.
        weight = model.action_expert.blocks[PROBE_LAYER].self_attn.o.weight
        self.projection_weight_fp32 = weight.detach().to(dtype=torch.float32).clone()
        super().__init__(model, compiled=compiled)
        self.feature_fn = self.compile(interaction_features)

    def _prefix_segment(self, end):
        """Only the two all-fresh prefix segments; suffix uses the frozen method."""
        mot, expert = self.model.mot, self.model.action_expert
        enabled = self.probe_enabled
        from fastwam.models.wan22.mot import flash_attention

        def run(x, t_mod, ctx, ctx_mask, freqs, vk, vv, mask, cache):
            updated = list(cache)
            influence = probe_gate = probe_residual = None
            for layer in range(end):
                before = x
                block = expert.blocks[layer]
                q, k, v, residual_x, gate, shift, scale, mlp_gate, _ = mot._build_expert_attention_io(
                    expert=expert, block=block, x=x, freqs=freqs, t_mod=t_mod)
                mixed = flash_attention(q=q, k=torch.cat([vk[layer], k], dim=1),
                    v=torch.cat([vv[layer], v], dim=1), num_heads=mot.num_heads,
                    ctx_mask=mask.to(device=q.device))
                x = mot._apply_expert_post_block_tensor(block=block, residual_x=residual_x,
                    mixed_attn_out=mixed, gate_msa=gate, shift_mlp=shift, scale_mlp=scale,
                    gate_mlp=mlp_gate, context=ctx, context_mask=ctx_mask)
                residual = x - before
                updated[layer] = residual
                if enabled and layer == PROBE_LAYER:
                    # Real MoT q/k/v are [B,S,H*Dh], already normalized + RoPE'd.
                    # Real action mask is [32, world_tokens+32]; ellipsis also
                    # preserves optional batch/head broadcast axes in diagnostics.
                    assert q.ndim == k.ndim == v.ndim == 3
                    assert q.shape[1] == k.shape[1] == v.shape[1] == ACTION_TOKENS
                    assert mixed.shape == q.shape
                    assert mask.ndim >= 2 and mask.shape[-2] == ACTION_TOKENS
                    world_tokens = vk[layer].shape[1]
                    assert mask.shape[-1] == world_tokens + ACTION_TOKENS
                    action_mask = mask[..., :QUERY_TOKENS, world_tokens:]
                    action_only = flash_attention(q=q[:, :QUERY_TOKENS], k=k, v=v,
                        num_heads=mot.num_heads, ctx_mask=action_mask.to(device=q.device))
                    influence = mixed[:, :QUERY_TOKENS].float() - action_only.float()
                    assert gate.ndim == 3 and gate.shape[1] in (1, ACTION_TOKENS)
                    probe_gate = gate[:, :QUERY_TOKENS]
                    probe_residual = residual[:, :QUERY_TOKENS]
            return x, tuple(updated), influence, probe_gate, probe_residual

        return run

    def make_first(self):
        expert = self.model.action_expert
        segment = self._prefix_segment(30)

        def first(latents, context, context_mask, vk, vv, mask, timestep):
            x, _t, t_mod, ctx, cm, freqs = expert.prepare(action_tokens=latents,
                timestep=timestep, context=context, context_mask=context_mask)
            x, cache, influence, _, _ = segment(x, t_mod, ctx, cm, freqs, vk, vv, mask, (x,) * 30)
            return expert.post(x), cache, influence

        return first

    def make_second(self):
        expert = self.model.action_expert
        segment = self._prefix_segment(3)

        def second(latents, context, context_mask, vk, vv, mask, timestep, cache):
            x, _t, t_mod, ctx, cm, freqs = expert.prepare(action_tokens=latents,
                timestep=timestep, context=context, context_mask=context_mask)
            x, cache, influence, gate, residual = segment(
                x, t_mod, ctx, cm, freqs, vk, vv, mask, cache)
            return x, t_mod, ctx, cm, freqs, cache, influence, gate, residual

        return second

    def prefix(self, latents, context, context_mask, vk, vv, mask, ts, ds):
        t0 = ts[0].unsqueeze(0).to(dtype=latents.dtype, device=self.model.device)
        pred, cache, influence0 = self.first(latents, context, context_mask, vk, vv, mask, t0)
        latents = self.model.infer_action_scheduler.step(pred, ds[0], latents)
        t1 = ts[1].unsqueeze(0).to(dtype=latents.dtype, device=self.model.device)
        x, tm, ctx, cm, freqs, cache, influence1, gate1, residual1 = self.second(
            latents, context, context_mask, vk, vv, mask, t1, cache)
        if self.probe_enabled:
            features = self.feature_fn(influence0, influence1, gate1, residual1,
                                       self.projection_weight_fp32)
        else:
            features = torch.zeros(FEATURE_COUNT, device=latents.device, dtype=torch.float32)
        return latents, x, tm, ctx, cm, freqs, cache, features
