"""Fixed-region, native-dtype V-dose matching at the first budget fork.

All nine regions are supplied from round four; no selection, new random draw,
or label is used. Layers 7 and 29 are matched separately. Search is finite and
quantization can prevent 5% matching: failed matches are retained and flagged.
No full candidate suffix is computed.
"""
from __future__ import annotations

import torch

from intervention_probe import InterventionProbe, VARIANT_NAMES


DOSE_FRACTIONS = (0.5, 1.0)
EPS = 1e-12


def _match_doses(original, endpoint, search_steps=16):
    """Vectorized bounded search; tensors [unique_region,batch,4,channel].

    endpoint uses the preceding experiment's native-dtype ring mean. The
    returned native values, not an ideal real-valued interpolation, are what
    the model will see. Best means closest among the finite sampled alphas.
    """
    if original.shape != endpoint.shape or original.ndim != 4:
        raise ValueError('Expected matching [region,batch,patch,channel] endpoints')
    if original.dtype != endpoint.dtype or original.device != endpoint.device:
        raise ValueError('Endpoint dtype/device must match original V')
    if not 1 <= int(search_steps) <= 32:
        raise ValueError('Search must use one to thirty-two bounded bisection steps')
    origin = original.float()
    direction = endpoint.float() - origin
    raw_norm = direction.flatten(1).norm(dim=-1)
    common_target = 0.8 * raw_norm.min()
    factors = origin.new_tensor(DOSE_FRACTIONS)
    target = (factors[:, None] * common_target).expand(-1, original.shape[0])
    lo, hi = torch.zeros_like(target), torch.ones_like(target)
    best_alpha = torch.zeros_like(target)
    best_norm = torch.zeros_like(target)
    best_error = target.clone()
    best_values = original[None].expand(len(DOSE_FRACTIONS), *original.shape).clone()

    def keep(values, norm, alpha):
        nonlocal best_alpha, best_norm, best_error, best_values
        error = (norm - target).abs()
        better = (error < best_error) | ((error == best_error) & (alpha < best_alpha))
        best_values = torch.where(better[..., None, None, None], values, best_values)
        best_alpha = torch.where(better, alpha, best_alpha)
        best_norm = torch.where(better, norm, best_norm)
        best_error = torch.where(better, error, best_error)

    full = endpoint[None].expand_as(best_values)
    keep(full, raw_norm[None].expand_as(target), hi)
    # Start with the real-valued linear estimate, then bracket using the actual
    # quantized norm; no alpha outside [0,1] is ever considered.
    alpha = (target / raw_norm.clamp_min(EPS)[None]).clamp(0., 1.)
    for _ in range(int(search_steps) + 1):
        values = (origin[None] + alpha[..., None, None, None] * direction[None]).to(original.dtype)
        norm = (values.float() - origin[None]).flatten(2).norm(dim=-1)
        keep(values, norm, alpha)
        lower = norm < target
        lo = torch.where(lower, alpha, lo)
        hi = torch.where(lower, hi, alpha)
        alpha = (lo + hi) * 0.5
    relative_error = best_error / target.clamp_min(EPS)
    positive_target = target > EPS
    valid = positive_target & (relative_error <= 0.05)
    elements = original[0].numel()
    return dict(values=best_values, alpha=best_alpha, actual_norm=best_norm,
                actual_rms=best_norm / (elements ** 0.5), relative_error=relative_error,
                valid=valid, raw_norm=raw_norm, common_target=common_target,
                requested_target=factors * common_target)


class EqualDoseProbe:
    """Return {'features': flat tensors, 'metadata': JSON-serializable dict}.

    regions must be the preceding state's nine-item metadata['region_details'].
    The caller verifies state/input hashes before supplying it. Invalid slots
    remain invalid; every valid region/ring must match the sealed geometry.
    """

    def __init__(self, model, schedules=None, search_steps=16):
        if not 1 <= int(search_steps) <= 32:
            raise ValueError('search_steps must be between one and thirty-two')
        self.model = model
        self.base = InterventionProbe(model, schedules=schedules)
        self.branch = self.base.branch
        self.layout = self.base.layout
        self.search_steps = int(search_steps)
        self.metadata = {
            'schema': 'fixed_region_equal_v_dose_v1',
            'variant_names': list(VARIANT_NAMES),
            'dose_fractions': list(DOSE_FRACTIONS),
            'dose_axis_order': ['dose', 'variant', 'budget'],
            'budget_order': [97, 165],
            'budget_layers': {'97': 7, '165': 29},
            'grid_size': [self.layout['height'], self.layout['width']],
            'region_source': 'unchanged previous-round region_details; no region reselection or random draws',
            'direction_endpoint': 'same previous-round native ring-mean replacement; both region and ring exclude seams',
            'common_target': 'within each state and budget layer: 0.8 times minimum original L2 among all valid unique region interventions',
            'dose_levels': '0.5 and 1.0 times the common target; computed separately for each budget/layer',
            'alpha_bounds': [0.0, 1.0],
            'search': 'endpoint checks, linear initial alpha, then bounded bisection; closest actual native-dtype L2 sample retained, ties favor smaller alpha',
            'bisection_steps': self.search_steps,
            'search_candidate_evaluations_including_endpoints': self.search_steps + 3,
            'dose_validity': 'positive target and actual native-dtype L2 relative error <= 0.05; mismatches retained, never silently accepted',
            'v_dose_support': 'all channels of the four replaced world patches; RMS/L2 exclude unchanged tokens',
            'difference_direction': 'D=clean165-clean97; response_b=intervened_clean_b-native_clean_b; interaction=response165-response97',
            'postblock_cost': '2 native + 2 same-value no-op + 4 per valid unique region; common33 excluded; max 40 extra',
            'suffixes_executed': False,
            'labels_used': False,
            'limitations': ['Native bf16 quantization can make a requested dose unattainable; actual norm, error and validity are required.',
                            'The two budgets intervene at different layers and use separate target doses; this is not a same-layer pure budget effect.',
                            'Matched L2 does not match perturbation direction, semantic content, attention strength, or downstream sensitivity.',
                            'Early third-step differences are not final-action changes or success effects.',
                            'No deployment latency claim is made.'],
        }

    def _fixed_regions(self, regions):
        if isinstance(regions, dict):
            regions = regions['region_details']
        if len(regions) != len(VARIANT_NAMES):
            raise ValueError('Expected exactly nine fixed region slots from the prior round')
        legal = {tuple(r['indices']): r for r in self.base.candidates}
        selected, details = [], []
        for name, supplied in zip(VARIANT_NAMES, regions):
            if supplied.get('name') != name:
                raise ValueError('Prior region names/order do not match the fixed schema')
            if not supplied.get('valid', False):
                selected.append(None)
                details.append(dict(name=name, valid=False))
                continue
            indices = tuple(int(x) for x in supplied['indices'])
            if indices not in legal:
                raise ValueError(f'Prior region is not a legal non-seam 2x2 box: {name}')
            r = legal[indices]
            if tuple(supplied['ring_indices']) != r['ring'] or int(supplied['view']) != r['view'] or tuple(supplied['box']) != r['box']:
                raise ValueError(f'Prior ring/view/box differs from verified geometry: {name}')
            selected.append(indices)
            details.append(dict(supplied))
        unique = list(dict.fromkeys(x for x in selected if x is not None))
        if not unique:
            raise ValueError('At least one valid fixed intervention region is required')
        ids = {region: i for i, region in enumerate(unique)}
        for key, detail in zip(selected, details):
            if key is not None:
                detail['unique_id'] = ids[key]
        return selected, unique, ids, legal, details

    @torch.no_grad()
    def __call__(self, state, args, regions):
        if len(state) != 9 or len(args) != 8 or len(state[6]) != 30 or state[0].shape[0] != 1:
            raise ValueError('Expected one common33 plan and the original eight arguments')
        selected, unique, uid, legal, details = self._fixed_regions(regions)
        device = state[0].device
        matched = {}
        for budget, layer in ((97, 7), (165, 29)):
            world = args[4][layer]
            originals = torch.stack([world[:, list(key)] for key in unique])
            endpoints = torch.stack([world[:, list(legal[key]['ring'])].float().mean(1, keepdim=True)
                                     .to(world.dtype).expand_as(world[:, list(key)]) for key in unique])
            matched[budget] = _match_doses(originals, endpoints, self.search_steps)

        scheduler = self.model.infer_action_scheduler
        x = state[1]
        for residual in state[6][3:]:
            x = x + residual
        pred1 = self.model.action_expert.post(x)
        third_input = scheduler.step(pred1, args[7][1], state[0])
        prepared = self.branch._prepare(third_input, 2, args)
        sigma = args[6][2].float() / float(scheduler.num_train_timesteps)
        calls = 0
        def clean(budget, key=None, replacement=None):
            nonlocal calls
            changed_args = args
            if key is not None:
                layer = 7 if budget == 97 else 29
                values = list(args[4])
                values[layer] = values[layer].clone()
                values[layer][:, list(key)] = replacement
                changed_args = (*args[:4], tuple(values), *args[5:])
            pred, _cache, _cap = self.branch._step(prepared, state[6], self.branch.bank[budget][2], changed_args)
            calls += 1
            return (third_input.float() - sigma * pred.float())[:, :8].clone()

        baseline = {b: clean(b) for b in (97, 165)}
        noop = {b: clean(b, unique[0], args[4][7 if b == 97 else 29][:, list(unique[0])]) for b in (97, 165)}
        exact = {str(b): bool(torch.equal(noop[b], baseline[b])) for b in (97, 165)}
        noop_error = {str(b): float((noop[b] - baseline[b]).abs().max()) for b in (97, 165)}
        if not all(exact.values()):
            raise RuntimeError(f'Within-run same-value V no-op must exactly match native branches: {noop_error}')
        computed = {b: [[clean(b, key, matched[b]['values'][dose, uid[key]]) for key in unique]
                         for dose in range(2)] for b in (97, 165)}
        zero = torch.zeros_like(baseline[97])
        actual = {b: torch.stack([torch.stack([computed[b][dose][uid[key]] if key is not None else zero
                                               for key in selected]) for dose in range(2)]) for b in (97, 165)}
        valid = torch.tensor([key is not None for key in selected], device=device, dtype=torch.bool)
        response = {b: torch.where(valid[None, :, None, None, None], actual[b] - baseline[b][None, None], 0.)
                    for b in (97, 165)}
        native_delta = baseline[165] - baseline[97]
        interaction = response[165] - response[97]
        shape = (2, len(VARIANT_NAMES), 2)
        norm, rms, alpha, error = [third_input.new_zeros(shape, dtype=torch.float32) for _ in range(4)]
        match_valid = torch.zeros(shape, dtype=torch.bool, device=device)
        raw_norm = third_input.new_zeros((len(VARIANT_NAMES), 2), dtype=torch.float32)
        indices = torch.zeros(len(VARIANT_NAMES), 4, dtype=torch.long, device=device)
        boxes = torch.zeros_like(indices)
        views = torch.full((len(VARIANT_NAMES),), -1, dtype=torch.long, device=device)
        ids = torch.full_like(views, -1)
        h, w = self.layout['height'], self.layout['width']
        rings = torch.zeros(len(VARIANT_NAMES), h * w, dtype=torch.bool, device=device)
        for slot, key in enumerate(selected):
            if key is None:
                continue
            r, i = legal[key], uid[key]
            indices[slot] = torch.tensor(key, device=device)
            boxes[slot] = torch.tensor(r['box'], device=device)
            views[slot], ids[slot] = r['view'], i
            rings[slot, list(r['ring'])] = True
            for j, budget in enumerate((97, 165)):
                m = matched[budget]
                norm[:, slot, j], rms[:, slot, j] = m['actual_norm'][:, i], m['actual_rms'][:, i]
                alpha[:, slot, j], error[:, slot, j] = m['alpha'][:, i], m['relative_error'][:, i]
                match_valid[:, slot, j], raw_norm[slot, j] = m['valid'][:, i], m['raw_norm'][i]
        common = torch.stack([matched[b]['common_target'] for b in (97, 165)])
        requested = torch.stack([matched[b]['requested_target'] for b in (97, 165)], dim=-1)
        out = dict(dose_fractions=third_input.new_tensor(DOSE_FRACTIONS, dtype=torch.float32),
                   baseline_clean97_tokens=baseline[97].clone(), baseline_clean165_tokens=baseline[165].clone(),
                   baseline_budget_delta_tokens=native_delta.clone(),
                   intervention_clean97_tokens=actual[97].clone(), intervention_clean165_tokens=actual[165].clone(),
                   response97_tokens=response[97].clone(), response165_tokens=response[165].clone(),
                   intervention_budget_delta_tokens=(actual[165] - actual[97]).clone(),
                   budget_delta_change_tokens=interaction.clone(),
                   variant_valid=valid, region_indices=indices, region_boxes=boxes, region_view=views,
                   region_unique_id=ids, ring_mask=rings.reshape(len(VARIANT_NAMES), h, w),
                   original_v_change_l2_by_budget=raw_norm,
                   common_target_l2_by_budget=common, requested_l2_by_dose_budget=requested,
                   actual_v_change_l2=norm, actual_v_change_rms=rms, alpha=alpha,
                   dose_relative_error=error, dose_match_valid=match_valid,
                   noop_exact=torch.tensor(all(exact.values()), device=device),
                   noop_max_abs=third_input.new_tensor(max(noop_error.values()), dtype=torch.float32))
        expected = 4 + 4 * len(unique)
        if calls != expected:
            raise RuntimeError(f'Expected {expected} post-block calls, counted {calls}')
        metadata = dict(self.metadata, actual_extra_postblock_calls=calls,
                        actual_fresh_calls_including_common33=33 + calls, unique_region_count=len(unique),
                        native_branch_postblock_calls=2, noop_postblock_calls=2,
                        intervention_postblock_calls=4 * len(unique),
                        noop_exact_by_budget=exact, noop_max_abs_by_budget=noop_error,
                        region_details=details, original_world_v_dtype=str(args[4][7].dtype),
                        common_target_l2_by_budget=[float(x) for x in common],
                        maximum_dose_relative_error=float(error[:, valid].max()),
                        dose_matches=int(match_valid[:, valid].sum()), dose_attempts=int(4 * valid.sum()),
                        mismatches_retained=True, output_tensor_names=sorted(out))
        return dict(features=out, metadata=metadata)
