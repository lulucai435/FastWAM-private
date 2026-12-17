"""Scoped one- or two-edge Action-DiT interventions for frozen inference."""
from __future__ import annotations

from contextlib import contextmanager
import importlib

import torch
import torch.nn.functional as F


@contextmanager
def remove_edges(model, edges):
    """Recompute targeted heads with removed KV columns; preserve all other heads.

    ``edges`` contains up to two `(layer, head, video|action|sham)` tuples.
    A sham recomputes one head with the unchanged mask. Distinct target heads
    may be in the same layer, but an individual head cannot occur twice.
    """
    assert 0 <= len(edges) <= 2
    targets = {}
    for layer, head, modality in edges:
        layer, head = int(layer), int(head)
        assert 0 <= layer < model.mot.num_layers
        assert 0 <= head < model.mot.num_heads
        assert modality in ('video', 'action', 'sham')
        assert (layer, head) not in targets
        targets[(layer, head)] = modality
    module = importlib.import_module(type(model.mot).__module__)
    original_attention = module.flash_attention
    original_step = model._denoise_action_with_video_cache
    absent = object()
    previous_step = model.__dict__.get('_denoise_action_with_video_cache', absent)
    active = False
    layer_index = 0
    calls = {key: 0 for key in targets}

    def attention(q, k, v, num_heads, ctx_mask=None, **kwargs):
        nonlocal layer_index
        if not active:
            return original_attention(q=q, k=k, v=v, num_heads=num_heads,
                                      ctx_mask=ctx_mask, **kwargs)
        layer = layer_index
        layer_index += 1
        selected = [(head, modality) for (candidate_layer, head), modality in targets.items()
                    if candidate_layer == layer]
        if not selected:
            return original_attention(q=q, k=k, v=v, num_heads=num_heads,
                                      ctx_mask=ctx_mask, **kwargs)
        assert not kwargs and ctx_mask is not None and ctx_mask.dtype == torch.bool
        batch, queries, width = q.shape
        keys = k.shape[1]
        video_tokens = keys - queries
        assert batch == 1 and video_tokens > 0 and width % num_heads == 0
        assert k.shape == v.shape and ctx_mask.shape == (queries, keys)
        dim = width // num_heads
        full = original_attention(q=q, k=k, v=v, num_heads=num_heads,
                                  ctx_mask=ctx_mask).reshape(batch, queries, num_heads, dim)
        output = full.clone()
        qh = q.reshape(batch, queries, num_heads, dim)
        kh = k.reshape(batch, keys, num_heads, dim)
        vh = v.reshape(batch, keys, num_heads, dim)
        for head, modality in selected:
            mask = ctx_mask.clone()
            if modality == 'video':
                mask[:, :video_tokens] = False
            elif modality == 'action':
                mask[:, video_tokens:] = False
            assert mask.any(-1).all(), 'Intervention left a query with no visible keys'
            changed = F.scaled_dot_product_attention(
                qh[:, :, head].unsqueeze(1), kh[:, :, head].unsqueeze(1),
                vh[:, :, head].unsqueeze(1), attn_mask=mask[None, None])
            output[:, :, head] = changed[:, 0]
            calls[(layer, head)] += 1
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
        yield calls
    finally:
        module.flash_attention = original_attention
        if previous_step is absent:
            delattr(model, '_denoise_action_with_video_cache')
        else:
            model._denoise_action_with_video_cache = previous_step
