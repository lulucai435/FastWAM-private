"""Scoped, eager Action-DiT attention recording and modality-edge interventions."""
from __future__ import annotations

from contextlib import contextmanager
import importlib
import math

import numpy as np
import torch
import torch.nn.functional as F


def probabilities(q, k, heads, mask):
    batch, queries, width = q.shape
    keys = k.shape[1]
    assert batch == 1 and width % heads == 0
    dim = width // heads
    qh = q.reshape(batch, queries, heads, dim).transpose(1, 2).float()
    kh = k.reshape(batch, keys, heads, dim).transpose(1, 2).float()
    score = qh @ kh.transpose(-1, -2) / math.sqrt(dim)
    return score.masked_fill(~mask[None, None], -torch.inf).softmax(-1)[0]


def masked_attention(q, k, v, heads, mask, head, original, original_mask):
    """Preserve every untouched head's original output exactly."""
    batch, queries, width = q.shape
    keys = k.shape[1]
    dim = width // heads
    full = original(q=q, k=k, v=v, num_heads=heads, ctx_mask=original_mask)
    qh = q.reshape(batch, queries, heads, dim)[:, :, head].unsqueeze(1)
    kh = k.reshape(batch, keys, heads, dim)[:, :, head].unsqueeze(1)
    vh = v.reshape(batch, keys, heads, dim)[:, :, head].unsqueeze(1)
    changed = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask[None, None])
    output = full.reshape(batch, queries, heads, dim).clone()
    output[:, :, head] = changed[:, 0]
    return output.reshape(batch, queries, width)


@contextmanager
def audit_attention(model, *, remove=None, capture_probabilities=False,
                    capture_step_inputs=False):
    """Observe all action self-attention calls or remove one head's modality edges.

    ``remove`` is ``(layer, head, 'video'|'action'|'sham')``. ``sham``
    recomputes the target head with its original mask to measure any numeric
    difference from the target-head attention path. Q/K/V, projections,
    residuals, and weights stay intact. All-zero rows are rejected.
    """
    module = importlib.import_module(type(model.mot).__module__)
    original = module.flash_attention
    original_step = model._denoise_action_with_video_cache
    original_prepare = model.video_expert.prepare
    absent = object()
    old = model.__dict__.get('_denoise_action_with_video_cache', absent)
    old_prepare = model.video_expert.__dict__.get('prepare', absent)
    trace = {'p': [], 'masks': [], 'step_inputs': [], 'velocity': [], 'timesteps': [],
             'video_tokens': None, 'action_tokens': None, 'video_grid': None}
    active = False
    layer = 0
    step_index = -1

    def prepare(*args, **kwargs):
        result = original_prepare(*args, **kwargs)
        frames, height, width, tokens = map(int, result[6:10])
        assert frames == 1 and height > 0 and width > 0
        assert height * width == tokens
        trace['video_grid'] = (height, width)
        return result

    def attention(q, k, v, num_heads, ctx_mask=None, **kwargs):
        nonlocal layer
        if not active:
            return original(q=q, k=k, v=v, num_heads=num_heads, ctx_mask=ctx_mask, **kwargs)
        assert not kwargs and ctx_mask is not None and ctx_mask.dtype == torch.bool
        current = layer
        layer += 1
        action_tokens = q.shape[1]
        video_tokens = k.shape[1] - action_tokens
        assert video_tokens > 0 and k.shape == v.shape
        assert ctx_mask.shape == (action_tokens, video_tokens + action_tokens)
        if trace['video_tokens'] is None:
            trace['video_tokens'] = video_tokens
            trace['action_tokens'] = action_tokens
        else:
            assert (trace['video_tokens'], trace['action_tokens']) == (video_tokens, action_tokens)
        if capture_probabilities:
            p = probabilities(q, k, num_heads, ctx_mask)
            assert torch.isfinite(p).all()
            assert float((p.sum(-1) - 1).abs().max()) < 2e-6
            trace['p'].append(p.detach().cpu().numpy())
            if current == 0 and step_index == 0:
                trace['masks'].append(ctx_mask.detach().cpu().numpy())
        if remove is None or current != remove[0]:
            return original(q=q, k=k, v=v, num_heads=num_heads, ctx_mask=ctx_mask)
        target_layer, head, modality = remove
        assert current == target_layer and 0 <= head < num_heads
        assert modality in ('video', 'action', 'sham')
        effective = ctx_mask.clone()
        if modality != 'sham':
            key_slice = slice(0, video_tokens) if modality == 'video' else slice(video_tokens, None)
            effective[:, key_slice] = False
        assert effective.any(-1).all(), 'Intervention left an attention query with no visible keys'
        return masked_attention(q, k, v, num_heads, effective, head, original, ctx_mask)

    def step(*args, **kwargs):
        nonlocal active, layer, step_index
        assert not active
        step_index += 1
        layer = 0
        active = True
        capture_this_step = bool(capture_step_inputs) and (
            capture_step_inputs is True or step_index in capture_step_inputs)
        if capture_this_step:
            trace['step_inputs'].append({
                'denoise_step': step_index,
                'latents_action': kwargs['latents_action'].detach().clone(),
                'timestep_action': kwargs['timestep_action'].detach().clone(),
                'context': kwargs['context'].detach().clone(),
                'context_mask': kwargs['context_mask'].detach().clone(),
                'video_cache_k': [x.detach().clone() for x in kwargs['video_cache_k']],
                'video_cache_v': [x.detach().clone() for x in kwargs['video_cache_v']],
                'action_attention_mask': kwargs['action_attention_mask'].detach().clone(),
            })
        trace['timesteps'].append(float(kwargs['timestep_action'].flatten()[0]))
        try:
            velocity = original_step(*args, **kwargs)
            assert layer == model.mot.num_layers
            if capture_this_step:
                trace['velocity'].append(velocity.detach().clone())
            return velocity
        finally:
            active = False

    module.flash_attention = attention
    model._denoise_action_with_video_cache = step
    model.video_expert.prepare = prepare
    try:
        yield trace
    finally:
        module.flash_attention = original
        if old is absent:
            delattr(model, '_denoise_action_with_video_cache')
        else:
            model._denoise_action_with_video_cache = old
        if old_prepare is absent:
            delattr(model.video_expert, 'prepare')
        else:
            model.video_expert.prepare = old_prepare


def summarize_probabilities(p, mask, video_tokens, camera_ids=None, eps=1e-12):
    """Return per-step/layer/head summaries from raw P[S,L,H,Q,K]."""
    assert p.ndim == 5 and p.shape[-1] == video_tokens + p.shape[-2]
    assert mask.shape == (p.shape[-2], p.shape[-1])
    video = p[..., :video_tokens].sum(-1)
    action = p[..., video_tokens:].sum(-1)
    visible_v = mask[:, :video_tokens].sum(-1).astype(np.float64)
    visible_a = mask[:, video_tokens:].sum(-1).astype(np.float64)
    density_v = video / visible_v
    density_a = action / visible_a
    entropy = -(p * np.log(np.maximum(p, eps))).sum(-1)
    conditional_video = p[..., :video_tokens] / np.maximum(video[..., None], eps)
    conditional_action = p[..., video_tokens:] / np.maximum(action[..., None], eps)
    result = {
        'video_mass': video.mean(-1), 'action_mass': action.mean(-1),
        'video_density': density_v.mean(-1), 'action_density': density_a.mean(-1),
        'specialization': np.log((density_v + eps) / (density_a + eps)).mean(-1),
        'entropy': entropy.mean(-1),
        'video_entropy': -(conditional_video * np.log(np.maximum(conditional_video, eps))).sum(-1).mean(-1),
        'action_entropy': -(conditional_action * np.log(np.maximum(conditional_action, eps))).sum(-1).mean(-1),
    }
    if camera_ids is not None:
        assert len(camera_ids) == video_tokens
        for camera in np.unique(camera_ids):
            camera_mass = p[..., :video_tokens][..., camera_ids == camera].sum(-1)
            result[f'camera_{camera}_mass'] = camera_mass.mean(-1)
            result[f'camera_{camera}_fraction'] = (camera_mass / np.maximum(video, eps)).mean(-1)
    return result
