"""Spatial visual events under current action attention; no fresh block calls.

The verified RoboTwin image layout is head 256x320 above two 128x160 wrist
views. Grid resolution is derived from the instantiated VAE and patch size,
then checked against the actual world K/V token count. V0 is read before the
first visual post-block's context cross-attention; it has no RoPE. Novelty is
local feature-match failure, not a predicted future observation or optical flow.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F


VIEW_NAMES = ('head', 'left', 'right')
EPS = 1e-12
TIE_EPS = 1e-6


def _layout(model, image_size):
    if tuple(image_size) != (384, 320):
        raise ValueError('Only the verified 384x320 RoboTwin deployment collage is supported')
    factor = int(model.vae.upsampling_factor)
    pt, ph, pw = (int(x) for x in model.video_expert.patch_size)
    if pt != 1:
        raise ValueError('Expected one observed temporal slice and temporal patch size one')
    sy, sx = factor * ph, factor * pw
    if any(v % s for v, s in ((384, sy), (320, sx), (256, sy), (160, sx))):
        raise ValueError('Image/view boundaries must align with the actual VAE/patch grid')
    h, w, split_y, split_x = 384 // sy, 320 // sx, 256 // sy, 160 // sx
    coords = torch.tensor([(y, x) for y in range(h) for x in range(w)], dtype=torch.long)
    views = torch.tensor([0 if y < split_y else (1 if x < split_x else 2)
                          for y, x in coords.tolist()], dtype=torch.long)
    offsets = [(0, 0)] + [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                          if (dy, dx) != (0, 0)]
    indices, allowed = [], []
    for j, (y, x) in enumerate(coords.tolist()):
        row, flags = [], []
        for dy, dx in offsets:
            yy, xx = y + dy, x + dx
            k = yy * w + xx if 0 <= yy < h and 0 <= xx < w else j
            good = 0 <= yy < h and 0 <= xx < w and views[k] == views[j]
            row.append(k if good else j)
            flags.append(bool(good))
        indices.append(row)
        allowed.append(flags)
    # Immediate neighbors of a collage seam have potentially mixed VAE context.
    boundary = torch.tensor([y in (split_y - 1, split_y) or
                             (y >= split_y and x in (split_x - 1, split_x))
                             for y, x in coords.tolist()], dtype=torch.bool)
    return dict(height=h, width=w, coords=coords, views=views,
                neighbors=torch.tensor(indices, dtype=torch.long),
                allowed=torch.tensor(allowed, dtype=torch.bool), boundary=boundary,
                vae_factor=factor, patch_size=(pt, ph, pw), pixel_stride=(sy, sx))


def _local_events(current, previous, layout):
    """Return flat [B,N] maps; displacement [B,N,2] is source->target (dy,dx)."""
    if current.shape != previous.shape or current.ndim != 3:
        raise ValueError('Current and previous V0 must have identical [batch,patch,channel] shapes')
    device = current.device
    neighbors = layout['neighbors'].to(device)
    allowed = layout['allowed'].to(device)
    coords = layout['coords'].to(device)
    now, old = current.float(), previous.float()
    now_norm, old_norm = now.norm(dim=-1), old.norm(dim=-1)
    now_valid, old_valid = now_norm > EPS, old_norm > EPS
    a = F.normalize(now, dim=-1, eps=EPS)
    b = F.normalize(old, dim=-1, eps=EPS)
    candidate_valid = allowed[None] & old_valid[:, neighbors]
    similarity = (a[:, :, None, :] * b[:, neighbors, :]).sum(-1).clamp(-1., 1.)
    similarity = torch.where(candidate_valid, similarity, -2.)
    best, choice = similarity.max(-1)
    # Including the original patch and preferring it on ties avoids invented
    # motion in repeated textures, flat regions, and identical observations.
    center_tied = candidate_valid[..., 0] & (similarity[..., 0] >= best - TIE_EPS)
    choice = torch.where(center_tied, torch.zeros_like(choice), choice)
    same = (now == old).all(-1) & now_valid & old_valid
    choice = torch.where(same, torch.zeros_like(choice), choice)
    valid = now_valid & candidate_valid.any(-1)
    selected = neighbors[None].expand(now.shape[0], -1, -1).gather(-1, choice[..., None]).squeeze(-1)
    displacement = (coords[None] - coords[selected]).float()
    displacement = torch.where(valid[..., None] & ~same[..., None], displacement, 0.)
    novelty = torch.where(valid & ~same, (1. - best).clamp(0., 2.), 0.)
    top = similarity.topk(2, dim=-1).values
    ambiguous = valid & ((top[..., 0] - top[..., 1]) <= TIE_EPS)
    return dict(novelty=novelty, displacement=displacement, valid=valid,
                ambiguous=ambiguous, match_index=selected,
                match_cosine=torch.where(valid, best, 0.))


def _view_statistics(attention, event, view_ids):
    """Attention/event [B,N]; all zero-norm failures carry separate validity."""
    enrich, motion, valid_counts, attention_valid, ambiguity = [], [], [], [], []
    for view in range(3):
        valid = event['valid'] & (view_ids[None] == view)
        count = valid.sum(-1).float()
        weight = attention * valid
        denom = weight.sum(-1)
        baseline = (event['novelty'] * valid).sum(-1) / count.clamp_min(1.)
        focus = (weight * event['novelty']).sum(-1) / denom.clamp_min(EPS)
        enrich.append(torch.where(denom > EPS, focus - baseline, 0.))
        # Displacement has no reliable interpretation for non-unique matches.
        unique_weight = weight * ~event['ambiguous']
        motion.append((unique_weight[..., None] * event['displacement']).sum(1) /
                      unique_weight.sum(-1).clamp_min(EPS)[:, None])
        valid_counts.append(count)
        attention_valid.append(denom > EPS)
        ambiguity.append((event['ambiguous'] & valid).sum(-1).float() / count.clamp_min(1.))
    return (torch.stack(enrich, -1), torch.stack(motion, 1),
            torch.stack(valid_counts, -1), torch.stack(attention_valid, -1),
            torch.stack(ambiguity, -1))


def _permutations(view_ids, count, seed):
    generator = torch.Generator(device='cpu').manual_seed(seed)
    rows = []
    for _ in range(count):
        perm = torch.arange(view_ids.numel())
        for view in range(3):
            idx = torch.where(view_ids == view)[0]
            perm[idx] = idx[torch.randperm(idx.numel(), generator=generator)]
        rows.append(perm)
    return torch.stack(rows)


def _add_mask(scores, mask):
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    if mask.ndim not in (2, 4):
        raise ValueError('Expected 2D, batch-3D, or 4D attention mask')
    mask = mask.to(device=scores.device)
    return scores.masked_fill(~mask, -torch.inf) if mask.dtype == torch.bool else scores + mask.float()


class SpatialProbe:
    """Flat tensor output and JSON metadata; no model forward or suffix call.

    previous_state is accepted for collector compatibility but not consumed:
    previous_args[4][0] is sufficient history. The caller must own/copy that V0
    across graph replay and verify episode, timestamps, and image layout.
    Identity control: probe(state,args,previous_state=state,previous_args=args).
    """

    def __init__(self, model, image_size=(384, 320), seed=20261113, permutations=32):
        if permutations < 1:
            raise ValueError('At least one within-view permutation is required')
        self.layout = _layout(model, image_size)
        self.heads = int(model.mot.num_heads)
        self.permutations = _permutations(self.layout['views'], int(permutations), int(seed))
        self.metadata = {
            'schema': 'spatial_event_probe_v1',
            'image_size': list(image_size),
            'grid_size': [self.layout['height'], self.layout['width']],
            'world_token_count': self.layout['views'].numel(),
            'vae_upsampling_factor': self.layout['vae_factor'],
            'video_patch_size': list(self.layout['patch_size']),
            'pixel_stride': list(self.layout['pixel_stride']),
            'view_order': list(VIEW_NAMES),
            'view_pixel_boxes_y0_x0_y1_x1': [[0, 0, 256, 320], [256, 0, 384, 160], [256, 160, 384, 320]],
            'layout_source': 'experiments/robotwin/fastwam_policy/deploy_policy.py:232-236',
            'layout_source_function': 'WorldActionRobotWinPolicy._build_robotwin_image_tensor',
            'geometry_check': 'actual model VAE/patch properties; world token count must match derived grid',
            'fresh_transformer_blocks': 0,
            'attention_queries': 'common33 layer2 current q, first eight action tokens, all heads',
            'attention_normalization': 'world-conditional spatial softmax; joint world/action mass stored separately',
            'event_features': 'current/previous layer0 V, before first visual context cross-attention and without RoPE',
            'event_matching': 'cosine best match in 3x3 same-view neighborhood; center wins ties within 1e-6',
            'displacement_units_and_order': 'grid cells (dy,dx), previous matched source to current target',
            'motion_statistics': 'attention-weighted displacement excludes non-unique matches',
            'shuffle_seed': int(seed), 'shuffle_count': int(permutations),
            'shuffle_scope': 'permute novelty and validity together within each camera, leaving attention unchanged',
            'history_requirement': 'previous_args from the immediate previous plan in the same episode and image layout',
            'candidate_suffixes_used': [],
            'cost': 'one 8-query QK world/action logit readout, local cosine matches, 32 small map permutations; no claim of zero latency',
            'limitations': ['Feature-match novelty is not future-prediction error or object/contact recognition.',
                            'VAE receptive fields can mix content near collage seams; boundary_map identifies them.',
                            'Repeated textures make displacement ambiguous; retain ambiguity_map and validity.',
                            'Missing history or zero-norm features yield zero maps plus validity=false.',
                            'Per-view focus enrichment does not specify whether 165 improves success.'],
        }

    @torch.no_grad()
    def __call__(self, state, args, previous_state=None, previous_args=None):
        del previous_state
        if len(state) != 9 or len(args) != 8 or len(state[7]) != 11:
            raise ValueError('Expected common33 ValidationSegments state and original eight arguments')
        q, action_k = state[7][4], state[7][5]
        world_k, current_v = args[3][2], args[4][0]
        h, w = self.layout['height'], self.layout['width']
        n = h * w
        if q.ndim != 3 or q.shape[1] != 8 or world_k.shape[1] != n or current_v.shape[1] != n:
            raise ValueError('Actual action/world shapes do not match the verified spatial layout')
        if q.shape[-1] != world_k.shape[-1] or q.shape[-1] % self.heads:
            raise ValueError('Incompatible Q/K head dimensions')
        batch, _, dim = q.shape
        def heads(x):
            return x.float().reshape(batch, x.shape[1], self.heads, dim // self.heads).transpose(1, 2)
        scores = torch.matmul(heads(q), heads(torch.cat((world_k, action_k), 1)).transpose(-1, -2)) / math.sqrt(dim // self.heads)
        scores = _add_mask(scores, args[5][..., :8, :])
        world_scores = scores[..., :n]
        world_lse, joint_lse = world_scores.logsumexp(-1), scores.logsumexp(-1)
        attention_valid = torch.isfinite(world_lse) & torch.isfinite(joint_lse)
        safe_scores = torch.where(attention_valid[..., None], world_scores, 0.)
        attention = safe_scores.softmax(-1) * attention_valid[..., None]
        mass = torch.where(attention_valid, (world_lse - joint_lse).exp(), 0.)
        mean_attention = attention.mean((1, 2))
        history_valid = previous_args is not None
        previous_v = previous_args[4][0] if history_valid else current_v
        event = _local_events(current_v, previous_v, self.layout)
        if not history_valid:
            event['valid'] = torch.zeros_like(event['valid'])
            event['ambiguous'] = torch.zeros_like(event['ambiguous'])
        view_ids = self.layout['views'].to(q.device)
        enrichment, displacement, valid_counts, view_valid, ambiguous_fraction = _view_statistics(mean_attention, event, view_ids)
        # Batch permutations to avoid 32 repetitions of small GPU reductions.
        perm = self.permutations.to(q.device)
        copies = perm.shape[0]
        shuffled_event = {
            key: event[key][:, perm].transpose(0, 1).reshape(copies * batch, n)
            for key in ('novelty', 'valid', 'ambiguous')}
        shuffled_event['displacement'] = event['displacement'][:, perm].transpose(0, 1).reshape(copies * batch, n, 2)
        repeated_attention = mean_attention[None].expand(copies, -1, -1).reshape(copies * batch, n)
        shuffle = _view_statistics(repeated_attention, shuffled_event, view_ids)[0].reshape(copies, batch, 3)
        out = {}
        for i, view in enumerate(VIEW_NAMES):
            out[f'novelty_focus_excess_{view}'] = enrichment[:, i].mean()
            out[f'motion_dy_{view}'] = displacement[:, i, 0].mean()
            out[f'motion_dx_{view}'] = displacement[:, i, 1].mean()
            out[f'shuffle_percentile_{view}'] = (shuffle[..., i] <= enrichment[None, :, i]).float().mean()
            out[f'shuffle_excess_std_{view}'] = shuffle[..., i].std(unbiased=False)
            out[f'ambiguous_fraction_{view}'] = ambiguous_fraction[:, i].mean()
        out.update(history_valid=torch.tensor(history_valid, device=q.device, dtype=torch.bool),
                   attention_map=attention.reshape(batch, self.heads, 8, h, w).clone(),
                   attention_mean_map=mean_attention.reshape(batch, h, w).clone(),
                   world_mass=mass.clone(), attention_valid=attention_valid.clone(),
                   novelty_map=event['novelty'].reshape(batch, h, w).clone(),
                   displacement_map=event['displacement'].reshape(batch, h, w, 2).clone(),
                   valid_map=event['valid'].reshape(batch, h, w).clone(),
                   ambiguity_map=event['ambiguous'].reshape(batch, h, w).clone(),
                   match_index_map=event['match_index'].reshape(batch, h, w).clone(),
                   match_cosine_map=event['match_cosine'].reshape(batch, h, w).clone(),
                   view_id_map=view_ids.reshape(h, w).clone(),
                   boundary_map=self.layout['boundary'].to(q.device).reshape(h, w).clone(),
                   enrichment_by_view=enrichment.clone(), shuffle_enrichment=shuffle.clone(),
                   displacement_by_view=displacement.clone(), valid_count_by_view=valid_counts.clone(),
                   view_attention_valid=view_valid.clone())
        self.metadata['scalar_feature_names'] = sorted(k for k, v in out.items() if v.ndim == 0)
        self.metadata['array_names'] = sorted(k for k, v in out.items() if v.ndim != 0)
        return out


def calibration():
    """Small deterministic CPU calibration, independent of weights and CUDA."""
    model = SimpleNamespace(vae=SimpleNamespace(upsampling_factor=16),
                            video_expert=SimpleNamespace(patch_size=(1, 2, 2)))
    layout = _layout(model, (384, 320))
    n, w = layout['views'].numel(), layout['width']
    old = torch.eye(n + 1, dtype=torch.float32)[:n].unsqueeze(0)
    identical = _local_events(old, old.clone(), layout)
    identity_zero = bool((identical['novelty'] == 0).all() and
                         (identical['displacement'] == 0).all() and identical['valid'].all())
    current = old.clone()
    source, target = 3 * w + 3, 3 * w + 4
    current[:, target] = old[:, source]
    moved = _local_events(current, old, layout)
    direction_correct = bool(torch.equal(moved['displacement'][0, target], torch.tensor([0., 1.])))
    views, neighbors = layout['views'], layout['neighbors']
    no_cross_view = bool((views[neighbors][layout['allowed']] ==
                          views[:, None].expand_as(neighbors)[layout['allowed']]).all())
    current = old.clone()
    source, target = 7 * w + 2, 8 * w + 2
    current[:, target] = old[:, source]
    crossed = _local_events(current, old, layout)
    rejected_cross_view = bool(crossed['match_index'][0, target] != source and crossed['novelty'][0, target] > .9)
    event = dict(novelty=torch.zeros(1, n), displacement=torch.zeros(1, n, 2),
                 valid=torch.ones(1, n, dtype=torch.bool), ambiguous=torch.zeros(1, n, dtype=torch.bool))
    event['novelty'][0, 3 * w + 3] = 1.
    focused = torch.zeros(1, n); focused[0, 3 * w + 3] = 1.
    elsewhere = torch.zeros(1, n); elsewhere[0, 3 * w + 4] = 1.
    inside = _view_statistics(focused, event, views)[0][0, 0]
    outside = _view_statistics(elsewhere, event, views)[0][0, 0]
    enrichment_direction = bool(inside > 0 and outside < 0 and inside > outside)
    perm = _permutations(views, 32, 20261113)
    shuffle_within_view = bool((views[perm] == views[None]).all())
    shuffle_deterministic = bool(torch.equal(perm, _permutations(views, 32, 20261113)))
    zero = _local_events(torch.zeros_like(old), torch.zeros_like(old), layout)
    invalid_guard = bool(not zero['valid'].any() and torch.isfinite(zero['novelty']).all() and
                         torch.isfinite(zero['displacement']).all())
    checks = dict(identity_zero=identity_zero, displacement_source_to_target_correct=direction_correct,
                  neighborhoods_stay_within_view=no_cross_view, cross_view_match_rejected=rejected_cross_view,
                  synthetic_enrichment_direction=enrichment_direction, shuffle_within_view=shuffle_within_view,
                  shuffle_deterministic=shuffle_deterministic, zero_norm_validity_guard=invalid_guard)
    return dict(passed=all(checks.values()), checks=checks, device='cpu', grid_size=[12, 10],
                synthetic_inside_enrichment=float(inside), synthetic_outside_enrichment=float(outside))
