"""Eager-path Action-DiT attention correctness simulation for Gate B/C.

This retains full projections and uses dense masks. It is not an acceleration.
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib

import numpy as np
import torch
import torch.nn.functional as F

from assign_heads import masks


def selected_mask(rule: str) -> np.ndarray:
    names = ("FULL", "ACTION_ONLY", "VIDEO_ONLY", "VIDEO_PLUS_LOCAL_ACTION")
    return masks()[names.index(rule)]


def attention(q, k, v, original_mask, head_masks):
    """SDPA over original post-RoPE QKV; one joint softmax per head/query."""
    assert q.shape == (1, 32, 3072) and k.shape == v.shape == (1, 130, 3072)
    assert original_mask.shape == (32, 130) and original_mask.dtype == torch.bool
    assert head_masks.shape == (24, 32, 130) and head_masks.dtype == torch.bool
    effective = head_masks & original_mask.unsqueeze(0)
    assert bool(effective.any(-1).all()), "Every query must retain an originally visible key"
    qh = q.reshape(1, 32, 24, 128).transpose(1, 2)
    kh = k.reshape(1, 130, 24, 128).transpose(1, 2)
    vh = v.reshape(1, 130, 24, 128).transpose(1, 2)
    out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=effective.unsqueeze(0))
    return out.transpose(1, 2).contiguous().reshape(1, 32, 3072)


@contextmanager
def intervene(model, *, mode: str, pilot: tuple[int, int, str] | None = None,
              assignment: np.ndarray | None = None):
    """Run only the eager Action-DiT denoising path under a scoped hook.

    Modes: identity, pilot, pilot_full_group, assignment, assignment_full_group.
    The latter control uses the same all-head SDPA call as assignment.
    """
    assert mode in ("identity", "pilot", "pilot_full_group", "assignment", "assignment_full_group")
    assert (pilot is None) != (assignment is None) if mode != "identity" else True
    module = importlib.import_module(type(model.mot).__module__)
    original = module.flash_attention
    denoise = model._denoise_action_with_video_cache
    absent = object()
    old = model.__dict__.get("_denoise_action_with_video_cache", absent)
    active = False
    layer = 0
    step_index = -1
    calls = []
    rule_masks = masks()
    if assignment is not None:
        assert assignment.shape in ((30, 24), (30, 24, 32, 130))
        if assignment.ndim == 2:
            assert np.issubdtype(assignment.dtype, np.integer) and np.all(assignment < 4)
            assignment = rule_masks[assignment]
        assert assignment.dtype == np.bool_

    def wrapped(q, k, v, num_heads, ctx_mask=None, **kw):
        nonlocal layer
        if not active:
            return original(q=q, k=k, v=v, num_heads=num_heads, ctx_mask=ctx_mask, **kw)
        assert not kw and num_heads == 24 and ctx_mask is not None
        assert q.shape == (1, 32, 3072) and k.shape == v.shape == (1, 130, 3072)
        assert ctx_mask.shape == (32, 130)
        current = layer
        layer += 1
        if mode == "identity" or (pilot is not None and current != pilot[0]):
            out = original(q=q, k=k, v=v, num_heads=num_heads, ctx_mask=ctx_mask)
        elif pilot is not None:
            target, head, rule = pilot
            assert current == target and 0 <= head < 24
            baseline = original(q=q, k=k, v=v, num_heads=num_heads, ctx_mask=ctx_mask)
            hmask = ctx_mask if mode == "pilot_full_group" else torch.as_tensor(
                selected_mask(rule), device=q.device) & ctx_mask
            qh = q.reshape(1, 32, 24, 128)[:, :, head, :].unsqueeze(1)
            kh = k.reshape(1, 130, 24, 128)[:, :, head, :].unsqueeze(1)
            vh = v.reshape(1, 130, 24, 128)[:, :, head, :].unsqueeze(1)
            candidate = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=hmask)
            original_heads = baseline.reshape(1, 32, 24, 128)
            out = torch.cat((original_heads[:, :, :head], candidate.transpose(1, 2),
                             original_heads[:, :, head + 1:]), dim=2).reshape(1, 32, 3072)
        else:
            rule = torch.as_tensor(assignment[current], device=q.device)
            if mode == "assignment_full_group":
                rule = torch.ones_like(rule)
            out = attention(q, k, v, ctx_mask, rule)
        calls.append((step_index, current))
        return out

    def step(*args, **kwargs):
        nonlocal active, layer, step_index
        assert not active
        step_index += 1
        layer = 0
        active = True
        try:
            result = denoise(*args, **kwargs)
            assert layer == 30
            return result
        finally:
            active = False

    module.flash_attention = wrapped
    model._denoise_action_with_video_cache = step
    try:
        yield calls
    finally:
        module.flash_attention = original
        if old is absent:
            delattr(model, "_denoise_action_with_video_cache")
        else:
            model._denoise_action_with_video_cache = old
