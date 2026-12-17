"""Observational, single native future-slot Video-DiT probe.

No rollout or residual analysis is launched here. In particular, slot 1 is not
an E=10 target: the released LIBERO cadence puts its endpoint at +16 actions.
"""

from __future__ import annotations

from typing import Any

import torch
from einops import rearrange

from fastwam.models.wan22.wan_video_dit import flash_attention, sinusoidal_embedding_1d


PROBE_SEEDS = (0, 1, 2, 3)


def require_native_replan_alignment(
    executed_actions: int, *, video_stride: int = 4, vae_temporal_factor: int = 4
) -> None:
    """Fail closed before pairing a slot-1 prediction with next-replan GT."""
    if video_stride <= 0 or vae_temporal_factor <= 0:
        raise ValueError("Video stride and VAE temporal factor must be positive")
    endpoint = video_stride * vae_temporal_factor
    if executed_actions != endpoint:
        raise ValueError(
            f"Native future slot 1 ends at +{endpoint} actions, not E={executed_actions}; "
            "do not compare it with this next-replan latent"
        )


def fixed_probe_noise(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    """Same CPU float32 Gaussian tensor for a given shape/seed, no global RNG use."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu")


@torch.no_grad()
def probe_native_future_slot(model, cache: dict[str, Any], noise: torch.Tensor) -> dict[str, Any]:
    """One Video NFE at sigma=1 for native slot 1, using existing observation KV.

    `cache` must come from the SAME model's infer_action(return_video_probe_cache=True).
    This returns a future prediction, not a next-replan residual. It deliberately
    does not label the prediction as z_(k+1) or infer the control cadence.
    """
    expert = model.video_expert
    if model.training:
        raise ValueError("Future probe requires an eval-mode model")
    if expert.action_conditioned or expert.video_attention_mask_mode != "first_frame_causal":
        raise ValueError("Probe requires unconditioned-action, first_frame_causal Video-DiT")
    if tuple(expert.patch_size)[0] != 1 or not expert.seperated_timestep:
        raise ValueError("Probe requires temporal patch size 1 and separated timesteps")
    if expert.control_adapter is not None:
        raise ValueError("Control-adapter models are not supported by this probe")
    observed = cache["first_frame_latents"]
    if observed.ndim != 5 or observed.shape[2] != 1 or tuple(noise.shape) != tuple(observed.shape):
        raise ValueError("Noise must match the [B,C,1,H,W] observation latent shape")
    if len(cache["video_k"]) != model.mot.num_layers or len(cache["video_v"]) != model.mot.num_layers:
        raise ValueError("Observation cache must contain every Video-DiT layer")
    noise = noise.to(device=observed.device, dtype=observed.dtype)
    patch_h, patch_w = expert.patch_size[1:]
    if noise.shape[3] % patch_h or noise.shape[4] % patch_w:
        raise ValueError("Noise spatial dimensions must be divisible by the Video-DiT patch size")
    batch = noise.shape[0]
    tokens_per_frame = (noise.shape[3] // patch_h) * (noise.shape[4] // patch_w)
    if tokens_per_frame != cache["tokens_per_frame"]:
        raise ValueError("Future and observed slots must have the same spatial grid")
    cache_shape = (batch, tokens_per_frame, expert.num_heads * expert.attn_head_dim)
    for key, value in zip(cache["video_k"], cache["video_v"]):
        if tuple(key.shape) != cache_shape or tuple(value.shape) != cache_shape:
            raise ValueError("Unexpected observation KV shape")
        if key.device != noise.device or value.device != noise.device:
            raise ValueError("Observation KV and future noise must be on the same device")

    # Do not call expert.prepare(noise): it treats the first local slot as a
    # clean observation and zeros its timestep. EVERY token here is future.
    timestep_value = float(model.infer_video_scheduler.num_train_timesteps)
    token_timesteps = noise.new_full((batch * tokens_per_frame,), timestep_value)
    t = expert.time_embedding(sinusoidal_embedding_1d(expert.freq_dim, token_timesteps))
    t = t.reshape(batch, tokens_per_frame, expert.hidden_dim)
    t_mod = expert.time_projection(t).unflatten(2, (6, expert.hidden_dim))
    patches = expert.patchify(noise)
    f, h, w = patches.shape[2:]
    x = rearrange(patches, "b c f h w -> b (f h w) c").contiguous()
    # Preserve temporal position 1. Only frequencies, not observation tokens,
    # are constructed for the two-slot coordinate system.
    freqs = expert.get_freqs(2, h, w)[tokens_per_frame:]
    attention_mask = torch.ones(
        (tokens_per_frame, 2 * tokens_per_frame), dtype=torch.bool, device=noise.device
    )
    layer_shapes = []
    for index, block in enumerate(expert.blocks):
        q, k, v, residual, gate, shift_mlp, scale_mlp, gate_mlp, _ = model.mot._build_expert_attention_io(
            expert=expert, block=block, x=x, freqs=freqs, t_mod=t_mod
        )
        keys = torch.cat([cache["video_k"][index], k], dim=1)
        values = torch.cat([cache["video_v"][index], v], dim=1)
        mixed = flash_attention(
            q=q, k=keys, v=values, num_heads=expert.num_heads, ctx_mask=attention_mask
        )
        x = model.mot._apply_expert_post_block_tensor(
            block=block, residual_x=residual, mixed_attn_out=mixed, gate_msa=gate,
            shift_mlp=shift_mlp, scale_mlp=scale_mlp, gate_mlp=gate_mlp,
            context=cache["video_context"], context_mask=cache["video_context_mask"],
        )
        layer_shapes.append({"layer": index, "query_tokens": q.shape[1], "key_tokens": keys.shape[1]})
    velocity = expert.post(x, t, f, h, w)
    # Repository training target is epsilon-z. Use the noise actually supplied
    # to the model (including its dtype conversion), and accumulate in float32.
    prediction = noise.float() - velocity.float()
    return {
        "prediction": prediction.detach().cpu(), "velocity": velocity.float().detach().cpu(),
        "input_noise": noise.float().detach().cpu(),
        "trace": {"sigma": 1.0, "timestep": timestep_value, "native_slot": 1,
                  "video_nfe": 1, "action_nfe": 0, "observation_prefills": 0,
                  "layer_shapes": layer_shapes},
    }
