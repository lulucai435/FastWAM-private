"""Causal cache-refresh candidates at the shared 30 + 3 fresh-block prefix.

This file deliberately imports no runtime or CUDA-only implementation. All
readouts are pure torch and work with CPU tensors. No candidate suffix, future
action, or outcome enters BudgetProbe. Call the probe before collecting labels.

Three hypotheses, not established benefit predictors:
  * Observed residual refresh: r(step 1, layers 0:3) - r(step 0, layers 0:3).
  * Agreement of that correction with the current world-conditioned read.
  * Signed cache-age exposure of the actual, non-nested 97/165 schedules.

Head projections are local readouts with downstream residuals held fixed. They
are NOT final-action reuse errors, Jacobians, bounds, or causal world effects.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F


QUERY_TOKENS = 8
GRIPPERS = (6, 13)
ARMS = tuple(i for i in range(14) if i not in GRIPPERS)
EPS = 1e-12


def _rms(x):
    return x.float().square().mean().sqrt()


def _cosine(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return (a * b).sum() / (a.square().sum() * b.square().sum()).sqrt().clamp_min(EPS)


def _summary(out, name, action):
    """Action is [batch, eight near-horizon tokens, fourteen dimensions]."""
    a = action.float()
    energy = a.square().mean(-1)
    total = energy.sum().clamp_min(EPS)
    out[name + '_rms'] = _rms(a)
    out[name + '_token_peak'] = energy.sqrt().max()
    out[name + '_grip_peak'] = a[..., GRIPPERS].abs().max()
    out[name + '_grip_rms'] = _rms(a[..., GRIPPERS])
    out[name + '_arm_rms'] = _rms(a[..., ARMS])
    out[name + '_peak_energy_share'] = energy.max() / total
    out[name + '_first2_energy_share'] = energy[:, :2].sum() / total
    # 1 for a coherent direction across the eight action tokens, 0 if cancelling.
    out[name + '_time_coherence'] = a.sum(1).norm(dim=-1).sum() / a.norm(dim=-1).sum().clamp_min(EPS)


def _alignment(out, name, correction, reference):
    out[name + '_cos'] = _cosine(correction, reference)
    out[name + '_arm_cos'] = _cosine(correction[..., ARMS], reference[..., ARMS])
    out[name + '_grip_cos'] = _cosine(correction[..., GRIPPERS], reference[..., GRIPPERS])
    # Signed, amplitude-sensitive projection, unlike cosine alone.
    out[name + '_signed_projection'] = (correction * reference).sum() / reference.square().sum().sqrt().clamp_min(EPS)
    a = correction.square().sum(-1)
    b = reference.square().sum(-1)
    out[name + '_token_overlap'] = (a.sqrt() * b.sqrt()).sum() / (a.sum() * b.sum()).sqrt().clamp_min(EPS)


def _attention(q, k, v, heads, mask):
    """Same SDPA primitive/layout as mot.flash_attention; no GPU dependency."""
    def split(x):
        return x.reshape(x.shape[0], x.shape[1], heads, -1).transpose(1, 2)
    result = F.scaled_dot_product_attention(
        split(q.contiguous()), split(k.contiguous()), split(v.contiguous()),
        attn_mask=mask.to(device=q.device).contiguous(), dropout_p=0.0)
    return result.transpose(1, 2).reshape(q.shape[0], q.shape[1], -1)


def _schedule_bank(schedules):
    if schedules is None:
        path = Path(__file__).resolve().parent.parent / 'low97_rescue_20261112_v2/SCHEDULES.json'
        schedules = json.loads(path.read_text())
    if 'arms' in schedules:
        schedules = {row['calls']: row for row in schedules['arms']}
    result = {}
    for budget in (97, 165):
        item = schedules.get(budget, schedules.get(str(budget)))
        if isinstance(item, dict):
            item = item['mask']
        if item is None:
            raise ValueError(f'Missing {budget} schedule')
        mask = tuple(tuple(bool(x) for x in row) for row in item)
        if len(mask) != 10 or any(len(row) != 30 for row in mask):
            raise ValueError('Expected ten denoising steps and thirty layers')
        if any(mask[0]) or any(mask[1][:3]):
            raise ValueError('Schedules must include the common 30 + 3 prefix')
        if sum(not skip for row in mask for skip in row) != budget:
            raise ValueError(f'Schedule does not have {budget} fresh calls')
        result[budget] = mask
    return result


class BudgetProbe:
    """Return a flat tensor dictionary; metadata is a JSON-serializable property.

    state: the nine outputs of ValidationSegments.main_prefix.
    args: original (latents, context, context_mask, vk, vv, mask, ts, ds).
    previous_action: optional ALREADY CHOSEN previous plan [B,32,14] (or
        [32,14]); its tokens 8:16 overlap this plan's tokens 0:8. Never pass a
        current plan's candidate suffix here. Missing history yields zeros plus
        history_valid=False. The caller owns episode/reset/chronology checks.

    All output tensors are newly calculated or cloned, so subsequent CUDA Graph
    replay cannot overwrite them. No input tensor is modified. There is no
    persistent plan history and no model/scheduler/block forward call.
    """

    def __init__(self, model, schedules=None):
        if not isinstance(model.action_expert.head, torch.nn.Linear):
            raise TypeError('This probe requires the existing linear action head')
        if model.mot.num_layers != 30:
            raise ValueError('This probe requires thirty world/action layers')
        head = model.action_expert.head
        self.hw = head.weight.detach().float().clone()
        self.hb = None if head.bias is None else head.bias.detach().float().clone()
        self.ow = model.action_expert.blocks[2].self_attn.o.weight.detach().float().clone()
        if self.hw.shape[0] != 14 or self.ow.shape[0] != self.hw.shape[1]:
            raise ValueError('Expected fourteen actions and compatible attention output width')
        self.heads = model.mot.num_heads
        self.train_steps = float(model.infer_action_scheduler.num_train_timesteps)
        self.schedules = _schedule_bank(schedules)
        self.mask = {b: torch.tensor(m, dtype=torch.bool, device=self.hw.device)
                     for b, m in self.schedules.items()}
        low, high = self.schedules[97], self.schedules[165]
        shared = sum(not a and not b for ar, br in zip(low, high) for a, b in zip(ar, br))
        self.metadata = {
            'schema': 'budget_probe_v1',
            'decision_point': 'first denoise all 30 + second denoise first 3',
            'shared_prefix_fresh_blocks': 33,
            'additional_fresh_transformer_blocks': 0,
            'additional_attention_calls': 2,
            'attention_layout': 'matched eight-query joint-current and action-only at layer 2',
            'additional_cached_tail': '27 residual additions + one float32 linear head; no fresh blocks',
            'head_readout_dtype': 'float32, including the cached-clean head readout',
            'candidate_suffixes_used': [],
            'previous_action_source': 'only previously chosen plan; caller validates chronological overlap',
            'schedule_fresh_counts': {'97': 97, '165': 165, 'shared': shared,
                                      '97_only': 97 - shared, '165_only': 165 - shared},
            'schedule_sha256': {
                str(b): hashlib.sha256(json.dumps(m, separators=(',', ':')).encode()).hexdigest()
                for b, m in self.schedules.items()},
            'families': {
                'refresh': 'online prefix-only: observed early-layer fresh-minus-cached residuals, local action projections and coherence',
                'world': 'online with two extra attention calls: current joint-minus-action-only local action readout; alignment with refresh',
                'schedule': 'online prefix-only structural extrapolation: first-step 30-layer residuals weighted by actual cache-age contrast',
                'history': 'online only when a previous chosen plan with known eight-token advancement is supplied',
            },
            'schedule_formula': 'c_l=sum_s ds_s*(age165_s,l-age97_s,l)/(sigma1-sigma0); predicted165_minus97=alpha*sum_l c_l*W*r0_l',
            'schedule_alpha': 'least-squares scalar fitting W*(r1-r0) to W*r0 across observed layers 0:3 and near eight tokens',
            'schedule_age': 'sigma at most recent fresh call minus current sigma, zero at fresh calls; first step initializes every layer',
            'limitations': [
                'Early-layer residual changes include input/denoise/text/MLP effects, not isolated world causation.',
                'Linear head projections hold downstream residuals fixed and are not final-action error estimates.',
                'Schedule contrast extrapolates one scalar early-layer drift to later layers and ignores state feedback/nonlinearity.',
                '97 and 165 are non-nested; signed exposure can cancel and high budget need not help.',
                'World ablation re-normalizes attention and changes action-token mass; it is not pure world attention output.',
                'Finite zero-norm guards return zero; history validity and drift fit quality must accompany the values.',
                'No latency claim is made; eager collection overhead requires separate deployment measurement.',
            ],
        }

    def _schedule_coefficients(self, sigma, ds):
        coefficients, ages = {}, {}
        interval = sigma[1] - sigma[0]
        # Degenerate denoise schedules cannot support a slope estimate.
        valid = interval.abs() > EPS
        safe_interval = torch.where(valid, interval, interval.new_ones(()))
        for budget in (97, 165):
            last = sigma[0].expand(30).clone()
            rows = [torch.zeros_like(last)]
            for step in range(1, 10):
                last = torch.where(self.mask[budget][step], last, sigma[step])
                rows.append(last - sigma[step])
            ages[budget] = torch.stack(rows)
            coefficients[budget] = (ds[:, None] * ages[budget]).sum(0) / safe_interval
        delta = torch.where(valid, coefficients[165] - coefficients[97], 0.0)
        return delta, ages, valid

    @torch.no_grad()
    def __call__(self, state, args, previous_action=None):
        if len(state) != 9 or len(args) != 8 or len(state[6]) != 30:
            raise ValueError('Expected ValidationSegments nine-element state and eight original arguments')
        h0, r0, h1, r1, clean0 = state[8]
        del h0, h1
        if len(r0) != 3 or len(r1) != 3:
            raise ValueError('Both denoise steps must expose three residuals')
        first = torch.stack([r0[i] if i < 3 else state[6][i] for i in range(30)])
        if first.ndim != 4 or first.shape[2] < QUERY_TOKENS:
            raise ValueError('Expected [layer,batch,action_token,hidden] residuals')
        sigma = args[6].float() / self.train_steps
        ds = args[7].float()
        if sigma.shape != (10,) or ds.shape != (10,):
            raise ValueError('Expected ten scalar denoise timesteps and deltas')
        first8 = first[:, :, :QUERY_TOKENS].float()
        drift = torch.stack(r1)[:, :, :QUERY_TOKENS].float() - first8[:3]
        projected_first = F.linear(first8, self.hw)
        projected_drift = F.linear(drift, self.hw)
        per_layer = -sigma[1] * projected_drift
        refresh = per_layer.sum(0)
        out = {}
        _summary(out, 'refresh', refresh)
        for layer in range(3):
            out[f'refresh_l{layer}_rms'] = _rms(per_layer[layer])
            out[f'refresh_l{layer}_grip_peak'] = per_layer[layer, ..., GRIPPERS].abs().max()
            out[f'refresh_l{layer}_hidden_relative'] = _rms(drift[layer]) / _rms(first8[layer]).clamp_min(EPS)
        out['refresh_layer_coherence'] = refresh.norm() / per_layer.flatten(1).norm(dim=1).sum().clamp_min(EPS)
        out['refresh_hidden_rms'] = _rms(drift)
        out['refresh_action_relative'] = _rms(projected_drift) / _rms(projected_first[:3]).clamp_min(EPS)

        cached_hidden = state[1]
        for residual in state[6][3:]:
            cached_hidden = cached_hidden + residual
        cached_clean = state[0].float() - sigma[1] * F.linear(cached_hidden.float(), self.hw, self.hb)
        clean8 = cached_clean[:, :QUERY_TOKENS]
        convergence = clean8 - clean0[:, :QUERY_TOKENS].float()
        _summary(out, 'cached_convergence', convergence)
        _alignment(out, 'refresh_convergence', refresh, convergence)

        # Use matched eight-query calls. The captured joint1 was sliced from a
        # native 32-query call and can differ solely because of SDPA backends.
        cap = state[7]
        if len(cap) != 11:
            raise ValueError('Expected the eleven-value layer-2 attention capture')
        q, ka, va, gate, action_mask = cap[4], cap[5], cap[6], cap[8], cap[10]
        kw, vw = args[3][2], args[4][2]
        joint = _attention(q, torch.cat((kw, ka), 1), torch.cat((vw, va), 1),
                           self.heads, args[5][..., :QUERY_TOKENS, :])
        action_only = _attention(q, ka, va, self.heads, action_mask)
        world_hidden = F.linear(joint.float() - action_only.float(), self.ow) * gate.float()
        world = -sigma[1] * F.linear(world_hidden, self.hw)
        _summary(out, 'world', world)
        _alignment(out, 'refresh_world', refresh, world)
        _alignment(out, 'refresh_l2_world', per_layer[2], world)
        # Weight correction by current interaction location, not global world RMS.
        world_token_strength = world.square().mean(-1).sqrt()
        world_token_weight = world_token_strength / world_token_strength.mean().clamp_min(EPS)
        _summary(out, 'world_local_refresh', refresh * world_token_weight[..., None])

        coefficients, ages, interval_valid = self._schedule_coefficients(sigma, ds)
        basis = projected_first[:3]
        alpha = (projected_drift * basis).sum() / basis.square().sum().clamp_min(EPS)
        fit = alpha * basis
        out['schedule_drift_alpha'] = alpha
        out['schedule_drift_fit_cos'] = _cosine(projected_drift, fit)
        out['schedule_drift_unexplained_fraction'] = (projected_drift - fit).square().sum() / projected_drift.square().sum().clamp_min(EPS)
        weighted = coefficients[:, None, None, None] * projected_first
        structural = weighted.sum(0)
        estimate = alpha * structural
        _summary(out, 'schedule_structural', structural)
        _summary(out, 'schedule_delta', estimate)
        _alignment(out, 'schedule_refresh', estimate, refresh)
        _alignment(out, 'schedule_world', estimate, world)
        out['schedule_layer_coherence'] = structural.norm() / weighted.flatten(1).norm(dim=1).sum().clamp_min(EPS)
        out['schedule_positive_exposure_rms'] = _rms((weighted * (coefficients > 0)[:, None, None, None]).sum(0))
        out['schedule_negative_exposure_rms'] = _rms((weighted * (coefficients < 0)[:, None, None, None]).sum(0))
        # A count-based structural contrast is retained separately from age drift;
        # it makes the two exclusive sets visible without pretending nesting.
        low_only = ((~self.mask[97]) & self.mask[165]).sum(0).float()
        high_only = ((~self.mask[165]) & self.mask[97]).sum(0).float()
        out['schedule_97only_residual_rms'] = _rms((low_only[:, None, None, None] * projected_first).sum(0))
        out['schedule_165only_residual_rms'] = _rms((high_only[:, None, None, None] * projected_first).sum(0))

        valid_history = previous_action is not None
        revision = torch.zeros_like(clean8)
        if valid_history:
            previous = previous_action.detach().to(device=clean8.device, dtype=torch.float32)
            if previous.ndim == 2:
                previous = previous.unsqueeze(0)
            if previous.ndim != 3 or previous.shape[0] != clean8.shape[0] or previous.shape[1] < 16 or previous.shape[2] != 14:
                raise ValueError('previous_action must be the previous chosen [batch, >=16, 14] plan')
            revision = clean8 - previous[:, 8:16]
        _summary(out, 'plan_revision', revision)
        _alignment(out, 'refresh_revision', refresh, revision)
        _alignment(out, 'schedule_revision', estimate, revision)
        out['history_valid'] = torch.tensor(valid_history, dtype=torch.bool, device=clean8.device)
        out['schedule_interval_valid'] = interval_valid

        # These arrays are causal ingredients for diagnostic slicing, never
        # completed candidate outputs or outcome labels. Scalar screening can
        # use metadata['scalar_feature_names'] and ignore these arrays.
        out.update(refresh_layer_action_tokens=per_layer.clone(),
                   refresh_action_tokens=refresh.clone(),
                   world_action_tokens=world.clone(),
                   schedule_delta_action_tokens=estimate.clone(),
                   schedule_structural_action_tokens=structural.clone(),
                   first_residual_action_tokens=projected_first.clone(),
                   cached_clean8=clean8.clone(),
                   cached_convergence_tokens=convergence.clone(),
                   plan_revision_tokens=revision.clone(),
                   schedule_contrast_coefficients=coefficients.clone(),
                   schedule_age97=ages[97].clone(), schedule_age165=ages[165].clone())
        self.metadata['scalar_feature_names'] = sorted(k for k, v in out.items() if v.ndim == 0)
        self.metadata['causal_array_names'] = sorted(k for k, v in out.items() if v.ndim != 0)
        self.metadata['output_groups'] = {
            'extra_attention': sorted(k for k in out if k.startswith('world') or '_world' in k),
            'previous_chosen_action': sorted(k for k in out if 'revision' in k or k == 'history_valid'),
            'schedule_extrapolation': sorted(k for k in out if k.startswith('schedule')),
        }
        return out
