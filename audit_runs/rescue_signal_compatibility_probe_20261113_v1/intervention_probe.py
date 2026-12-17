"""Paid, local V-content interventions at the actual first 97/165 fork.

Only third-denoise clean predictions are computed; no completed suffix is run.
K, attention masks, action V and context remain fixed. Every changed world V
passes through the native fresh block's attention AND complete post-block.
The copied branch_probe.py and spatial_probe.py are read-only dependencies.
"""
from __future__ import annotations

import math

import torch

from branch_probe import BranchProbe
from spatial_probe import _layout, _add_mask


VARIANT_NAMES = ('attention_target', 'attention_random0', 'attention_random1', 'attention_random2',
                 'novelty_target', 'novelty_random0', 'novelty_random1', 'novelty_random2',
                 'fixed_attention')
EPS = 1e-12
GRIPPERS = (6, 13)


def _candidates(layout):
    h, w = layout['height'], layout['width']
    views, boundary = layout['views'], layout['boundary']
    candidates = []
    for y in range(h - 1):
        for x in range(w - 1):
            indices = (y * w + x, y * w + x + 1, (y + 1) * w + x, (y + 1) * w + x + 1)
            view = int(views[indices[0]])
            if any(int(views[j]) != view or bool(boundary[j]) for j in indices):
                continue
            ring = tuple(yy * w + xx for yy in range(max(0, y - 1), min(h, y + 3))
                         for xx in range(max(0, x - 1), min(w, x + 3))
                         if yy * w + xx not in indices and int(views[yy * w + xx]) == view
                         and not bool(boundary[yy * w + xx]))
            if ring:
                candidates.append(dict(indices=indices, ring=ring, view=view, box=(y, x, y + 2, x + 2)))
    if not candidates:
        raise ValueError('The verified layout has no legal non-seam 2x2 region with a same-view ring')
    return candidates


def _replace_v(world_v, region, noop=False):
    """Own a changed copy; original V, K, mask and action V are never written."""
    result = world_v.clone()
    indices = list(region['indices'])
    if noop:
        result[:, indices] = world_v[:, indices]
    else:
        # Compute a single same-view, outside-region ring mean in float32;
        # cast back once to preserve the native model's attention dtype.
        replacement = world_v[:, list(region['ring'])].float().mean(1, keepdim=True).to(world_v.dtype)
        result[:, indices] = replacement
    return result


def _projection(value, reference):
    # value [variant,batch,token,action], reference [batch,token,action].
    a, b = value.float().flatten(1), reference.float().flatten()
    return (a * b[None]).sum(-1) / b.norm().clamp_min(EPS)


def _cosine(value, reference):
    a, b = value.float().flatten(1), reference.float().flatten()
    return (a * b[None]).sum(-1) / (a.norm(dim=-1) * b.norm()).clamp_min(EPS)


class InterventionProbe:
    """__call__(state,args,spatial_maps) -> {'features': tensors, 'metadata': JSON}.

    spatial_maps requires fixed_attention (12-image label-free cohort mean).
    attention is an optional saved current map checked against a recomputation.
    novelty is optional; zero/missing novelty disables its four variant slots.
    All nine output slots retain VARIANT_NAMES order; filter variant_valid.
    This cohort-mean position control is transductive, not a deployed policy.
    """

    def __init__(self, model, schedules=None, seed=20261113, random_controls=3):
        if not 0 <= random_controls <= 3:
            raise ValueError('The fixed output layout supports zero to three random controls per target')
        self.model = model
        self.branch = BranchProbe(model, schedules=schedules)
        self.layout = _layout(model, (384, 320))
        self.candidates = _candidates(self.layout)
        self.seed, self.random_controls = int(seed), int(random_controls)
        self.metadata = {
            'schema': 'local_world_v_intervention_v1',
            'variant_names': list(VARIANT_NAMES),
            'grid_size': [self.layout['height'], self.layout['width']],
            'view_order': ['head', 'left', 'right'],
            'first_fork_step_zero_based': 2,
            'fork_fresh_layers': {'97': 7, '165': 29},
            'common_prefix_fresh_blocks': 33,
            'target_region': 'maximum summed score over same-view 2x2 boxes excluding collage boundary_map; row-major tie break',
            'attention_target_score': 'recomputed current layer2 common33 world-conditional attention averaged over all heads and first eight queries',
            'novelty_target_score': 'current attention multiplied by saved same-state local V0 novelty',
            'fixed_attention_control': 'same-batch 12-image mean attention, label-free but transductive; may be in a different camera',
            'replacement': 'replace only region world V with one mean over the outside-region same-camera one-cell Chebyshev ring; K/mask/actionV unchanged',
            'ring_seam_policy': 'both target box and outside-region same-camera ring exclude boundary_map cells; empty rings invalidate candidates',
            'random_controls': self.random_controls,
            'random_seed_by_target': {'attention': self.seed, 'novelty': self.seed + 1},
            'random_selection': 'uniform without replacement from other legal boxes in that target camera; overlaps allowed and recorded',
            'difference_direction': 'budget delta=clean165-clean97; response_b=intervened_clean_b-native_clean_b; interaction=response165-response97',
            'v_change_dose': 'RMS and L2 norm of actual native-dtype world V changes over the four replaced patches only, columns [97,165]',
            'region_attention_mass': 'sum of the four patch weights in the current common33 layer2 world-conditional head/query mean map',
            'no_op': 'same-index original V replacement through both complete branch computations; strict exact gate',
            'postblock_cost': '2 native + 2 no-op + 2 per unique intervention region, excluding common33; maximum 22 extra',
            'suffixes_executed': False,
            'limitations': ['Internal V replacement is a feature intervention, not a pixel-level causal manipulation.',
                            'Third-step clean differences are early behavior, not final action or success differences.',
                            'Repeated/overlapping regions are dependent controls and explicitly identified.',
                            'No free-compute or deployment-speed claim is made.',
                            'Gripper coordinates 6/13 retain normalized signed values; open/close polarity is not assumed.'],
        }

    def _map(self, value, device, name):
        x = torch.as_tensor(value, device=device, dtype=torch.float32)
        h, w = self.layout['height'], self.layout['width']
        if x.shape not in ((h, w), (1, h, w), (h * w,), (1, h * w)):
            raise ValueError(f'{name} must be a single {h}x{w} spatial map, got {tuple(x.shape)}')
        if not bool(torch.isfinite(x).all()) or bool((x < 0).any()):
            raise ValueError(f'{name} must be finite and nonnegative')
        return x.reshape(h * w)

    def _current_attention(self, state, args):
        q, ka = state[7][4], state[7][5]
        kw = args[3][2]
        if q.shape[0] != 1 or q.shape[1] != 8 or kw.shape[1] != self.layout['views'].numel():
            raise ValueError('Expected a single common33 plan and the verified world token grid')
        heads = self.model.mot.num_heads
        d = q.shape[-1] // heads
        def split(x):
            return x.float().reshape(1, x.shape[1], heads, d).transpose(1, 2)
        scores = torch.matmul(split(q), split(torch.cat((kw, ka), 1)).transpose(-1, -2)) / math.sqrt(d)
        scores = _add_mask(scores, args[5][..., :8, :])
        world = scores[..., :kw.shape[1]]
        valid = torch.isfinite(world.logsumexp(-1)) & torch.isfinite(scores.logsumexp(-1))
        if not bool(valid.all()):
            raise ValueError('Every query/head must have visible world tokens for spatial region selection')
        return world.softmax(-1).mean((0, 1, 2))

    def _select(self, attention, novelty, fixed_attention):
        scores = torch.stack([attention[list(r['indices'])].sum() for r in self.candidates])
        attention_index = int(scores.argmax())
        fixed_scores = torch.stack([fixed_attention[list(r['indices'])].sum() for r in self.candidates])
        selected = [None] * len(VARIANT_NAMES)
        selected[0], selected[8] = attention_index, int(fixed_scores.argmax())
        novelty_valid = False
        if novelty is not None:
            nscore = attention * novelty
            candidate_novelty = torch.stack([nscore[list(r['indices'])].sum() for r in self.candidates])
            novelty_valid = bool(candidate_novelty.max() > EPS)
            if novelty_valid:
                selected[4] = int(candidate_novelty.argmax())
        for slot, seed in ((0, self.seed), (4, self.seed + 1)):
            if selected[slot] is None:
                continue
            target = self.candidates[selected[slot]]
            pool = [i for i, r in enumerate(self.candidates) if r['view'] == target['view'] and i != selected[slot]]
            generator = torch.Generator(device='cpu').manual_seed(seed)
            draws = torch.randperm(len(pool), generator=generator).tolist()[:self.random_controls]
            for offset, draw in enumerate(draws, 1):
                selected[slot + offset] = pool[draw]
        return selected, novelty_valid

    @torch.no_grad()
    def __call__(self, state, args, spatial_maps=None):
        if len(state) != 9 or len(args) != 8 or len(state[6]) != 30:
            raise ValueError('Expected common33 ValidationSegments state and original eight arguments')
        if spatial_maps is None or 'fixed_attention' not in spatial_maps:
            raise ValueError('Supply the fixed 12-map mean as spatial_maps["fixed_attention"]')
        device = state[0].device
        attention = self._current_attention(state, args)
        reference_error = attention.new_zeros(())
        reference_present = spatial_maps.get('attention') is not None
        reference_ok = True
        if reference_present:
            reference = self._map(spatial_maps['attention'], device, 'attention')
            reference_error = (attention - reference).abs().max()
            reference_ok = bool(torch.allclose(attention, reference, rtol=1e-4, atol=1e-6))
            if not reference_ok:
                raise ValueError(f'Current attention differs from saved spatial source: max_abs={float(reference_error)}')
        novelty = self._map(spatial_maps['novelty'], device, 'novelty') if spatial_maps.get('novelty') is not None else None
        fixed = self._map(spatial_maps['fixed_attention'], device, 'fixed_attention')
        selected, novelty_valid = self._select(attention, novelty, fixed)
        unique = list(dict.fromkeys(i for i in selected if i is not None))
        uid = {candidate: i for i, candidate in enumerate(unique)}

        scheduler = self.model.infer_action_scheduler
        x = state[1]
        for residual in state[6][3:]:
            x = x + residual
        pred1 = self.model.action_expert.post(x)
        third_input = scheduler.step(pred1, args[7][1], state[0])
        prepared = self.branch._prepare(third_input, 2, args)
        sigma = args[6][2].float() / float(scheduler.num_train_timesteps)
        calls = 0
        dose_rms, dose_norm = {}, {}
        def clean(budget, region=None, noop=False):
            nonlocal calls
            changed_args = args
            if region is not None:
                layer = 7 if budget == 97 else 29
                values = list(args[4])
                values[layer] = _replace_v(values[layer], region, noop=noop)
                if not noop:
                    change = values[layer][:, list(region['indices'])].float() - args[4][layer][:, list(region['indices'])].float()
                    dose_key = (budget, region['indices'])
                    dose_rms[dose_key] = change.square().mean().sqrt()
                    dose_norm[dose_key] = change.norm()
                changed_args = (*args[:4], tuple(values), *args[5:])
            pred, _cache, _cap = self.branch._step(prepared, state[6], self.branch.bank[budget][2], changed_args)
            calls += 1  # Validated schedules have exactly one complete fresh block.
            return (third_input.float() - sigma * pred.float())[:, :8].clone()

        baseline = {b: clean(b) for b in (97, 165)}
        noop_clean = {b: clean(b, self.candidates[selected[0]], noop=True) for b in (97, 165)}
        noop_exact = {str(b): bool(torch.equal(baseline[b], noop_clean[b])) for b in (97, 165)}
        noop_error = {str(b): float((baseline[b] - noop_clean[b]).abs().max()) for b in (97, 165)}
        if not all(noop_exact.values()):
            raise RuntimeError(f'Within-run same-value V intervention must be exact: {noop_error}')
        computed = {i: {b: clean(b, self.candidates[i]) for b in (97, 165)} for i in unique}
        zero = torch.zeros_like(baseline[97])
        actual = {b: torch.stack([computed[i][b] if i is not None else zero for i in selected]) for b in (97, 165)}
        valid = torch.tensor([i is not None for i in selected], device=device, dtype=torch.bool)
        responses = {b: torch.where(valid[:, None, None, None], actual[b] - baseline[b][None], 0.) for b in (97, 165)}
        native_delta = baseline[165] - baseline[97]
        budget_delta = actual[165] - actual[97]
        interaction = responses[165] - responses[97]
        h, w = self.layout['height'], self.layout['width']
        indices = torch.zeros(len(VARIANT_NAMES), 4, dtype=torch.long, device=device)
        boxes = torch.zeros_like(indices)
        views = torch.full((len(VARIANT_NAMES),), -1, dtype=torch.long, device=device)
        ids = torch.full_like(views, -1)
        rings = torch.zeros(len(VARIANT_NAMES), h * w, dtype=torch.bool, device=device)
        doses_rms = attention.new_zeros((len(VARIANT_NAMES), 2))
        doses_norm = torch.zeros_like(doses_rms)
        attention_mass = attention.new_zeros(len(VARIANT_NAMES))
        region_details = []
        for slot, candidate in enumerate(selected):
            detail = dict(name=VARIANT_NAMES[slot], valid=candidate is not None)
            if candidate is not None:
                r = self.candidates[candidate]
                indices[slot] = torch.tensor(r['indices'], device=device)
                boxes[slot] = torch.tensor(r['box'], device=device)
                views[slot], ids[slot] = r['view'], uid[candidate]
                rings[slot, list(r['ring'])] = True
                doses_rms[slot] = torch.stack([dose_rms[(b, r['indices'])] for b in (97, 165)])
                doses_norm[slot] = torch.stack([dose_norm[(b, r['indices'])] for b in (97, 165)])
                attention_mass[slot] = attention[list(r['indices'])].sum()
                detail.update(candidate_index=candidate, unique_id=uid[candidate], view=r['view'],
                              box=list(r['box']), indices=list(r['indices']), ring_indices=list(r['ring']),
                              ring_boundary_count=int(self.layout['boundary'][list(r['ring'])].sum()),
                              overlaps_attention_target=len(set(r['indices']) & set(self.candidates[selected[0]]['indices'])),
                              overlaps_novelty_target=(len(set(r['indices']) & set(self.candidates[selected[4]]['indices'])) if selected[4] is not None else None))
            region_details.append(detail)
        out = dict(baseline_clean97_tokens=baseline[97].clone(), baseline_clean165_tokens=baseline[165].clone(),
                   baseline_budget_delta_tokens=native_delta.clone(),
                   intervention_clean97_tokens=actual[97].clone(), intervention_clean165_tokens=actual[165].clone(),
                   response97_tokens=responses[97].clone(), response165_tokens=responses[165].clone(),
                   intervention_budget_delta_tokens=budget_delta.clone(), budget_delta_change_tokens=interaction.clone(),
                   variant_valid=valid, region_indices=indices, region_boxes=boxes, region_view=views,
                   region_unique_id=ids, ring_mask=rings.reshape(len(VARIANT_NAMES), h, w),
                   world_v_change_rms_by_budget=doses_rms, world_v_change_norm_by_budget=doses_norm,
                   region_attention_mass=attention_mass,
                   attention_map=attention.reshape(h, w).clone(), fixed_attention_map=fixed.reshape(h, w).clone(),
                   novelty_map=(torch.zeros_like(attention) if novelty is None else novelty).reshape(h, w).clone(),
                   attention_reference_max_abs=reference_error.clone(),
                   noop_max_abs=attention.new_tensor(max(noop_error.values())),
                   noop_exact=torch.tensor(all(noop_exact.values()), device=device))
        for name, value in (('response97', responses[97]), ('response165', responses[165]), ('budget_delta_change', interaction)):
            out[name + '_projection'] = _projection(value, native_delta)
            out[name + '_cosine'] = _cosine(value, native_delta)
            out[name + '_first2_projection'] = _projection(value[:, :, :2], native_delta[:, :2])
            out[name + '_last6_projection'] = _projection(value[:, :, 2:], native_delta[:, 2:])
            out[name + '_grip_projection'] = _projection(value[..., GRIPPERS], native_delta[..., GRIPPERS])
            out[name + '_grip_signed_mean'] = value[..., GRIPPERS].mean((1, 2))
        metadata = dict(self.metadata,
                        actual_extra_postblock_calls=calls, unique_region_count=len(unique),
                        native_branch_postblock_calls=2, noop_postblock_calls=2,
                        intervention_postblock_calls=2 * len(unique),
                        actual_fresh_calls_including_common33=33 + calls,
                        noop_exact_by_budget=noop_exact, noop_max_abs_by_budget=noop_error,
                        current_attention_reference_present=reference_present,
                        current_attention_reference_allclose=reference_ok,
                        current_attention_reference_max_abs=float(reference_error),
                        novelty_target_valid=novelty_valid, region_details=region_details,
                        causal_scope='Current observations/history for per-state targets; fixed cohort mean is offline transductive control',
                        output_tensor_names=sorted(out))
        if calls != 4 + 2 * len(unique):
            raise RuntimeError('Unexpected intervention branch call count')
        return dict(features=out, metadata=metadata)
