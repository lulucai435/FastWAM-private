"""Diagnostic FP32 cache arithmetic around the unchanged BF16 action blocks.

Fresh block outputs are returned directly. Only residual subtraction, storage,
and addition on reused positions change precision. This is not a deployment
speed claim and does not modify the frozen runtime module.
"""
from pathlib import Path

import torch
import runtime as frozen_runtime


BASE = Path(__file__).resolve().parents[1] / 'action_residual_acs_20261019_v1'
assert Path(frozen_runtime.__file__).resolve() == BASE / 'runtime.py'


def store_delta(before, after):
    assert before.dtype == after.dtype == torch.bfloat16
    return after.float() - before.float()


def apply_delta(current, residual):
    assert current.dtype == torch.bfloat16 and residual.dtype == torch.float32
    return (current.float() + residual).to(dtype=current.dtype)


class Float32DeltaActionLoop(frozen_runtime.ActionLoop):
    """Same action loop and scheduler, with FP32 residual cache arithmetic."""

    def make_step(self, row):
        model = self.model
        mot, expert = model.mot, model.action_expert
        observer = self.observer
        from fastwam.models.wan22.mot import flash_attention

        def step(latents_action, timestep_action, context, context_mask,
                 video_cache_k, video_cache_v, action_attention_mask, cache):
            x, _t, t_mod, ctx, ctx_mask, freqs = expert.prepare(
                action_tokens=latents_action, timestep=timestep_action,
                context=context, context_mask=context_mask)
            updated = []
            for layer, skip in enumerate(row):
                before = x
                if skip:
                    residual = cache[layer]
                    x = apply_delta(x, residual)
                else:
                    block = expert.blocks[layer]
                    q, k, v, residual_x, gate, shift, scale, mlp_gate, _ = mot._build_expert_attention_io(
                        expert=expert, block=block, x=x, freqs=freqs, t_mod=t_mod)
                    mixed = flash_attention(q=q, k=torch.cat([video_cache_k[layer], k], dim=1),
                        v=torch.cat([video_cache_v[layer], v], dim=1), num_heads=mot.num_heads,
                        ctx_mask=action_attention_mask.to(device=q.device))
                    x = mot._apply_expert_post_block_tensor(block=block, residual_x=residual_x,
                        mixed_attn_out=mixed, gate_msa=gate, shift_mlp=shift, scale_mlp=scale,
                        gate_mlp=mlp_gate, context=ctx, context_mask=ctx_mask)
                    residual = store_delta(before, x)
                updated.append(residual)
                if observer is not None:
                    observer(self.current_step, layer, before, x, residual, skip)
            return expert.post(x), updated
        return step
