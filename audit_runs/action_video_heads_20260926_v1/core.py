"""Diagnostic-only Action->current Video attention statistics and interventions."""
from contextlib import contextmanager
import importlib
import math

import numpy as np
import torch
import torch.nn.functional as F


def layout(height, width, cameras, orientation):
    if min(height, width, cameras) <= 0 or orientation not in ('horizontal', 'vertical'):
        raise ValueError('Invalid camera grid')
    extent = width if orientation == 'horizontal' else height
    if extent % cameras:
        raise ValueError('Camera seam crosses token patches')
    yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
    camera = (xx if orientation == 'horizontal' else yy) // (extent // cameras)
    x = ((xx % (width // cameras)) + .5) / (width // cameras) if orientation == 'horizontal' else (xx + .5) / width
    y = ((yy % (height // cameras)) + .5) / (height // cameras) if orientation == 'vertical' else (yy + .5) / height
    quadrant = 2 * (y >= .5) + (x >= .5)
    return dict(camera=camera.ravel(), quadrant=quadrant.ravel(), x=x.ravel(), y=y.ravel(),
                height=height, width=width, cameras=cameras, orientation=orientation)


def weights(q, k, heads, mask):
    b, n, hidden = q.shape
    if b != 1 or k.shape[0] != b or k.shape[2] != hidden or hidden % heads:
        raise ValueError('Unsupported Q/K dimensions')
    qh = q.float().reshape(b, n, heads, -1).transpose(1, 2)
    kh = k.float().reshape(b, k.shape[1], heads, -1).transpose(1, 2)
    score = qh @ kh.transpose(-1, -2) / math.sqrt(qh.shape[-1])
    if mask is not None:
        if mask.dtype == torch.bool:
            score = score.masked_fill(~mask, -torch.inf)
        else:
            score = score + mask.float()
    p = score.softmax(-1)
    if not torch.isfinite(p).all():
        raise ValueError('Nonfinite attention / fully masked query')
    return p[0]


def summarize(p, grid):
    """Return H,Q,F descriptors, H,V query-mean conditional spatial maps."""
    nv = grid['height'] * grid['width']
    if p.shape[-1] != nv + p.shape[-2]:
        raise ValueError('Expected current-video plus action keys only')
    video = p[..., :nv]
    mass = video.sum(-1)
    tiny = torch.finfo(p.dtype).tiny
    conditional = video / mass[..., None].clamp_min(tiny)
    entropy = lambda x: -(x * x.clamp_min(tiny).log()).sum(-1)
    columns = [mass, p[..., nv:].sum(-1), entropy(p) / math.log(p.shape[-1]),
               entropy(conditional) / math.log(nv), conditional.max(-1).values]
    names = ['video_mass', 'action_mass', 'joint_entropy', 'video_entropy', 'video_peak']
    for camera in range(grid['cameras']):
        selector = torch.as_tensor(grid['camera'] == camera, device=p.device)
        cmass = video[..., selector].sum(-1)
        cp = video[..., selector] / cmass[..., None].clamp_min(tiny)
        x = torch.as_tensor(grid['x'][grid['camera'] == camera], device=p.device, dtype=p.dtype)
        y = torch.as_tensor(grid['y'][grid['camera'] == camera], device=p.device, dtype=p.dtype)
        cx, cy = (cp * x).sum(-1), (cp * y).sum(-1)
        dispersion = (cp * ((x - cx[..., None]).square() + (y - cy[..., None]).square())).sum(-1)
        columns.extend([cmass, cmass / mass.clamp_min(tiny), cx, cy, dispersion])
        names.extend([f'camera{camera}_{s}' for s in ('mass', 'fraction', 'x', 'y', 'dispersion')])
        for region in range(4):
            sel = torch.as_tensor((grid['camera'] == camera) & (grid['quadrant'] == region), device=p.device)
            columns.append(video[..., sel].sum(-1))
            names.append(f'camera{camera}_quadrant{region}_mass')
    # Undefined conditional spatial descriptors carry zero when video/camera mass is zero.
    return torch.stack(columns, -1), conditional.mean(-2), names


def intervene(original, q, k, v, heads, mask, selected, removed):
    """Keep every unselected head exactly equal to original SDPA output."""
    result = original(q=q, k=k, v=v, num_heads=heads, ctx_mask=mask)
    b, nq, hidden = q.shape
    d = hidden // heads
    result = result.reshape(b, nq, heads, d).clone()
    keep = torch.ones(k.shape[1], dtype=torch.bool, device=k.device)
    keep[removed] = False
    if not keep.any():
        raise ValueError('Intervention removes every key')
    for head in selected:
        if not 0 <= head < heads:
            raise ValueError('Head out of range')
        qh = q.reshape(b, nq, heads, d)[:, :, head].unsqueeze(1)
        kh = k.reshape(b, k.shape[1], heads, d)[:, keep, head].unsqueeze(1)
        vh = v.reshape(b, v.shape[1], heads, d)[:, keep, head].unsqueeze(1)
        if mask is not None and mask.ndim != 2:
            raise ValueError('Expected production 2D action mask')
        mh = None if mask is None else mask[:, keep]
        result[:, :, head] = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mh)[:, 0]
    return result.reshape(b, nq, hidden)


@contextmanager
def diagnostic(model, grid_config, intervention=None, capture=True):
    """Scoped eager-only hooks; never enter a compiled graph or edit model sources."""
    module = importlib.import_module(type(model.mot).__module__)
    original = module.flash_attention
    denoise = model._denoise_action_with_video_cache
    prepare = model.video_expert.prepare
    record = dict(descriptors=[], maps=[], steps=[], calls=0, grid=None)
    active = dict(value=False, layer=0)
    # Restore instance dictionary exactly, including originally inherited methods.
    missing = object()
    old_denoise = model.__dict__.get('_denoise_action_with_video_cache', missing)
    old_prepare = model.video_expert.__dict__.get('prepare', missing)

    def prepared(*args, **kwargs):
        result = prepare(*args, **kwargs)
        frames, height, width, per_frame = map(int, result[6:10])
        if frames != 1 or result[0].shape[1] != per_frame or height * width != per_frame:
            raise ValueError('Only a single current observation frame is allowed')
        record['grid'] = layout(height, width, **grid_config)
        return result

    def attention(q, k, v, num_heads, ctx_mask=None, **kwargs):
        if not active['value']:
            return original(q=q, k=k, v=v, num_heads=num_heads, ctx_mask=ctx_mask, **kwargs)
        layer = active['layer']
        active['layer'] += 1
        grid = record['grid']
        nv = grid['height'] * grid['width']
        assert q.shape[1] == 32 and k.shape[1] == nv + q.shape[1]
        assert num_heads == model.mot.num_heads and q.shape[-1] // num_heads == model.mot.attn_head_dim
        record['calls'] += 1
        if capture:
            descriptors, spatial, names = summarize(weights(q, k, num_heads, ctx_mask), grid)
            record['descriptors'].append(descriptors.cpu().numpy())
            record['maps'].append(spatial.cpu().numpy())
            record['names'] = names
        if intervention and layer == intervention['layer']:
            mode = intervention['mode']
            removed = (np.arange(nv) if mode == 'video' else
                       np.flatnonzero(grid['camera'] == intervention['camera']) if mode == 'camera' else
                       np.flatnonzero((grid['camera'] == intervention['camera']) &
                                      (grid['quadrant'] == intervention['quadrant'])) if mode == 'region' else
                       np.array([], dtype=np.int64) if mode == 'sham' else None)
            if removed is None:
                raise ValueError(mode)
            return intervene(original, q, k, v, num_heads, ctx_mask, [intervention['head']], removed)
        return original(q=q, k=k, v=v, num_heads=num_heads, ctx_mask=ctx_mask, **kwargs)

    def step(*args, **kwargs):
        assert not active['value']
        active.update(value=True, layer=0)
        record['steps'].append(float(kwargs['timestep_action'].flatten()[0]))
        try:
            result = denoise(*args, **kwargs)
            assert active['layer'] == model.mot.num_layers
            return result
        finally:
            active['value'] = False

    module.flash_attention = attention
    model._denoise_action_with_video_cache = step
    model.video_expert.prepare = prepared
    try:
        yield record
    finally:
        module.flash_attention = original
        for obj, name, old in ((model, '_denoise_action_with_video_cache', old_denoise),
                               (model.video_expert, 'prepare', old_prepare)):
            if old is missing:
                delattr(obj, name)
            else:
                setattr(obj, name, old)
