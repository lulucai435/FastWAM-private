"""Eager, scoped Action-DiT KV-edge removal for closed-loop evaluation."""
from contextlib import contextmanager
import importlib

import torch
import torch.nn.functional as F


@contextmanager
def remove_edges(model, targets):
    """Remove (layer, head, modality) edges while preserving other head outputs."""
    targets_by_layer = {}
    for layer, head, modality in targets:
        assert modality in ("video", "action")
        targets_by_layer.setdefault(int(layer), []).append((int(head), modality))
    for items in targets_by_layer.values():
        assert len({head for head, _ in items}) == len(items)

    module = importlib.import_module(type(model.mot).__module__)
    original_attention = module.flash_attention
    original_step = model._denoise_action_with_video_cache
    absent = object()
    previous_step = model.__dict__.get("_denoise_action_with_video_cache", absent)
    active = False
    layer_index = 0
    counts = {layer: 0 for layer in targets_by_layer}

    def attention(q, k, v, num_heads, ctx_mask=None, **kwargs):
        nonlocal layer_index
        if not active:
            return original_attention(q=q, k=k, v=v, num_heads=num_heads,
                                      ctx_mask=ctx_mask, **kwargs)
        current = layer_index
        layer_index += 1
        items = targets_by_layer.get(current)
        if not items:
            return original_attention(q=q, k=k, v=v, num_heads=num_heads,
                                      ctx_mask=ctx_mask, **kwargs)
        assert not kwargs and ctx_mask is not None and ctx_mask.dtype == torch.bool
        batch, queries, width = q.shape
        video_tokens = k.shape[1] - queries
        assert batch == 1 and video_tokens > 0 and width % num_heads == 0
        assert k.shape == v.shape and ctx_mask.shape == (queries, k.shape[1])
        dim = width // num_heads
        output = original_attention(q=q, k=k, v=v, num_heads=num_heads,
                                    ctx_mask=ctx_mask).reshape(batch, queries, num_heads, dim).clone()
        qh = q.reshape(batch, queries, num_heads, dim)
        kh = k.reshape(batch, k.shape[1], num_heads, dim)
        vh = v.reshape(batch, v.shape[1], num_heads, dim)
        for head, modality in items:
            assert 0 <= head < num_heads
            mask = ctx_mask.clone()
            if modality == "video":
                mask[:, :video_tokens] = False
            else:
                mask[:, video_tokens:] = False
            assert mask.any(-1).all(), "Intervention left an empty attention row"
            changed = F.scaled_dot_product_attention(
                qh[:, :, head].unsqueeze(1), kh[:, :, head].unsqueeze(1),
                vh[:, :, head].unsqueeze(1), attn_mask=mask[None, None])
            output[:, :, head] = changed[:, 0]
        counts[current] += 1
        return output.reshape(batch, queries, width)

    def step(*args, **kwargs):
        nonlocal active, layer_index
        assert not active
        active = True
        layer_index = 0
        try:
            result = original_step(*args, **kwargs)
            assert layer_index == model.mot.num_layers
            return result
        finally:
            active = False

    module.flash_attention = attention
    model._denoise_action_with_video_cache = step
    try:
        yield counts
    finally:
        module.flash_attention = original_attention
        if previous_step is absent:
            delattr(model, "_denoise_action_with_video_cache")
        else:
            model._denoise_action_with_video_cache = previous_step
