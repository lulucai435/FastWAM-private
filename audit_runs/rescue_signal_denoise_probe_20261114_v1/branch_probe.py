"""The actual first 97/165 budget fork, before completing either candidate.

Both schedules share denoise steps 0 and 1 (30 + 3 fresh blocks). At step 2,
97 refreshes only layer 7 and 165 refreshes only layer 29. This probe evaluates
those two actual steps and retains their caches for continuation. It costs two
fresh blocks after the common 33; an online implementation reusing the chosen
branch would pay one extra fresh block, plus the readout work below.

Only __call__ produces online features. continue_to_end is an explicitly
separate diagnostic/continuation API; its completed actions are NEVER features.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F


ARMS = tuple(i for i in range(14) if i not in (6, 13))
GRIPPERS = (6, 13)
EPS = 1e-12


def _attention(q, k, v, heads, mask):
    # Same tensor layout and primitive as mot.flash_attention. Do not force a
    # different native-query layout for the actual branch's fresh block.
    def split(x):
        return x.reshape(x.shape[0], x.shape[1], heads, -1).transpose(1, 2)
    x = F.scaled_dot_product_attention(split(q), split(k), split(v),
                                       attn_mask=mask.to(device=q.device))
    return x.transpose(1, 2).reshape(q.shape[0], q.shape[1], -1)


def _cos(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return (a * b).sum() / (a.square().sum() * b.square().sum()).sqrt().clamp_min(EPS)


def _summary(out, name, value):
    a = value.float()
    energy = a.square().mean(-1)
    total = energy.sum().clamp_min(EPS)
    out[name + '_rms'] = a.square().mean().sqrt()
    out[name + '_token_peak'] = energy.sqrt().max()
    out[name + '_arm_rms'] = a[..., ARMS].square().mean().sqrt()
    out[name + '_grip_peak'] = a[..., GRIPPERS].abs().max()
    out[name + '_first2_energy_share'] = energy[:, :2].sum() / total
    out[name + '_last2_energy_share'] = energy[:, -2:].sum() / total
    out[name + '_left_grip_signed_mean'] = a[..., 6].mean()
    out[name + '_right_grip_signed_mean'] = a[..., 13].mean()


def _alignment(out, name, value, direction):
    out[name + '_cos'] = _cos(value, direction)
    out[name + '_arm_cos'] = _cos(value[..., ARMS], direction[..., ARMS])
    out[name + '_grip_cos'] = _cos(value[..., GRIPPERS], direction[..., GRIPPERS])
    out[name + '_signed_projection'] = (value * direction).sum() / direction.square().sum().sqrt().clamp_min(EPS)


def _schedules(schedules):
    if schedules is None:
        source = Path(__file__).resolve().parent.parent / 'low97_rescue_20261112_v2/SCHEDULES.json'
        schedules = json.loads(source.read_text())
    if 'arms' in schedules:
        schedules = {row['calls']: row for row in schedules['arms']}
    bank = {}
    for b in (97, 165):
        row = schedules.get(b, schedules.get(str(b)))
        if isinstance(row, dict):
            row = row['mask']
        if row is None:
            raise ValueError(f'Missing {b} schedule')
        mask = tuple(tuple(bool(v) for v in r) for r in row)
        if len(mask) != 10 or any(len(r) != 30 for r in mask):
            raise ValueError('Expected ten denoise steps and thirty layers')
        if sum(not v for r in mask for v in r) != b:
            raise ValueError(f'Incorrect fresh count for budget {b}')
        if any(mask[0]) or mask[1] != (False,) * 3 + (True,) * 27:
            raise ValueError('Required common first two denoise steps changed')
        expected_layer = 7 if b == 97 else 29
        if tuple(i for i, skip in enumerate(mask[2]) if not skip) != (expected_layer,):
            raise ValueError(f'Required first fork changed for budget {b}')
        bank[b] = mask
    return bank


class BranchProbe:
    """Use ValidationSegments' nine-output state and the original eight args.

    __call__ returns {'features': flat tensor dict,
                     'states': {budget: (latents_after_step2, tuple(cache))}}.
    All returned state and feature tensors own their storage. Inputs are never
    changed. Both branches start at the identical third-denoise input.
    continue_to_end(branch, budget, args) starts at step 3, without replaying the
    prefix or the already evaluated fork. It does not update the feature dict.
    """

    def __init__(self, model, schedules=None):
        if model.mot.num_layers != 30 or not isinstance(model.action_expert.head, torch.nn.Linear):
            raise ValueError('Expected thirty layers and a linear action head')
        self.model = model
        self.bank = _schedules(schedules)
        self.hw = model.action_expert.head.weight.detach().float().clone()
        if self.hw.shape[0] != 14:
            raise ValueError('Expected fourteen action dimensions')
        self.ow = {l: model.action_expert.blocks[l].self_attn.o.weight.detach().float().clone()
                   for l in (7, 29)}
        self.metadata = {
            'schema': 'first_budget_branch_v1',
            'common_prefix_fresh_blocks': 33,
            'additional_probe_fresh_blocks': 2,
            'fresh_blocks_at_decision': 35,
            'first_fork_step_zero_based': 2,
            'fork_fresh_layers': {'97': [7], '165': [29]},
            'additional_world_readout_attention_calls': 4,
            'world_readout_layout': 'two matched eight-query joint/action-only calls per fresh layer',
            'online_extra_fresh_if_chosen_branch_reused': 1,
            'online_total_fresh_if_chosen_branch_reused': {'97': 98, '165': 166},
            'additional_work': 'two branch preparations share one prepared input; cached additions, cloned branch caches, scalar summaries and linear projections also cost time',
            'diagnostic_full_candidates_in_features': False,
            'difference_direction': '165 minus 97 throughout',
            'clean_definition': 'third-step input float32 minus sigma2 times each native branch prediction float32',
            'latent_update_definition': 'difference of actual scheduler outputs, preserving native dtype rounding before float32 subtraction',
            'motion_reference': 'adjacent token differences clean1[:,1:9]-clean1[:,:8] from the shared second-step clean estimate',
            'gripper_semantics': 'indices 6 and 13 are signed normalized action coordinates; physical open/close polarity is not assumed',
            'schedule_sha256': {str(b): hashlib.sha256(json.dumps(m, separators=(',', ':')).encode()).hexdigest()
                                for b, m in self.bank.items()},
            'limitations': [
                'The two third-step branch differences are actual early differences, not completed-action or success differences.',
                'World readouts and residual-to-head projections are local readouts, not isolated causal world effects.',
                'World ablation changes attention normalization and action-token mass.',
                'Continuation equality must be gated against the existing same-prefix eager suffix on the actual model.',
                'No zero-overhead or measured deployment latency claim is made.',
            ],
        }

    def _prepare(self, latents, step, args):
        t = args[6][step].unsqueeze(0).to(dtype=latents.dtype, device=self.model.device)
        return self.model.action_expert.prepare(action_tokens=latents, timestep=t,
                                                context=args[1], context_mask=args[2])

    def _step(self, prepared, cache, row, args, capture=False):
        expert, mot = self.model.action_expert, self.model.mot
        x, _t, tm, ctx, cm, freqs = prepared
        updated, captures = [], []
        for layer, skip in enumerate(row):
            before = x
            if skip:
                residual = cache[layer]
                x = x + residual
            else:
                block = expert.blocks[layer]
                q, k, v, residual_x, gate, shift, scale, mgate, _ = mot._build_expert_attention_io(
                    expert=expert, block=block, x=x, freqs=freqs, t_mod=tm)
                mixed = _attention(q, torch.cat([args[3][layer], k], dim=1),
                                   torch.cat([args[4][layer], v], dim=1), mot.num_heads, args[5])
                x = mot._apply_expert_post_block_tensor(block=block, residual_x=residual_x,
                    mixed_attn_out=mixed, gate_msa=gate, shift_mlp=shift, scale_mlp=scale,
                    gate_mlp=mgate, context=ctx, context_mask=cm)
                residual = x - before
                if capture:
                    captures.append((layer, q[:, :8], k, v, gate[:, :8], residual - cache[layer]))
            updated.append(residual)
        return expert.post(x), tuple(updated), captures

    def _world_readout(self, cap, args, sigma):
        layer, q, k, v, gate, _ = cap
        kw, vw = args[3][layer], args[4][layer]
        mask = args[5][..., :8, :]
        action_mask = mask[..., kw.shape[1]:kw.shape[1] + k.shape[1]]
        joint = _attention(q.contiguous(), torch.cat((kw, k), 1).contiguous(),
                           torch.cat((vw, v), 1).contiguous(), self.model.mot.num_heads,
                           mask.contiguous())
        alone = _attention(q.contiguous(), k.contiguous(), v.contiguous(),
                           self.model.mot.num_heads, action_mask.contiguous())
        hidden = F.linear(joint.float() - alone.float(), self.ow[layer]) * gate.float()
        return -sigma * F.linear(hidden, self.hw)

    @torch.no_grad()
    def __call__(self, state, args):
        if len(state) != 9 or len(args) != 8 or len(state[6]) != 30:
            raise ValueError('Expected ValidationSegments state and original eight arguments')
        if args[6].shape != (10,) or args[7].shape != (10,):
            raise ValueError('Expected ten denoise timesteps and deltas')
        scheduler = self.model.infer_action_scheduler
        # Finish the fully shared second step in the native arithmetic order.
        x = state[1]
        for residual in state[6][3:]:
            x = x + residual
        pred1 = self.model.action_expert.post(x)
        third_input = scheduler.step(pred1, args[7][1], state[0])
        sigma1 = args[6][1].float() / float(scheduler.num_train_timesteps)
        sigma2 = args[6][2].float() / float(scheduler.num_train_timesteps)
        shared_clean = state[0].float() - sigma1 * pred1.float()
        prepared = self._prepare(third_input, 2, args)
        branch_states, clean, native_updates, worlds, refreshes = {}, {}, {}, {}, {}
        for budget in (97, 165):
            pred, cache, cap = self._step(prepared, state[6], self.bank[budget][2], args, capture=True)
            if len(cap) != 1:
                raise RuntimeError('The first fork must have exactly one fresh block per budget')
            latents = scheduler.step(pred, args[7][2], third_input)
            branch_states[budget] = (latents.detach().clone(), tuple(r.detach().clone() for r in cache))
            clean[budget] = third_input.float() - sigma2 * pred.float()
            native_updates[budget] = latents.float()
            worlds[budget] = self._world_readout(cap[0], args, sigma2)
            refreshes[budget] = -sigma2 * F.linear(cap[0][-1][:, :8].float(), self.hw)

        clean_delta = (clean[165] - clean[97])[:, :8]
        update_delta = (native_updates[165] - native_updates[97])[:, :8]
        motion = shared_clean[:, 1:9] - shared_clean[:, :8]
        convergence = shared_clean[:, :8] - state[8][4][:, :8].float()
        world_delta = worlds[165] - worlds[97]
        out = {}
        _summary(out, 'clean_delta', clean_delta)
        _summary(out, 'latent_update_delta', update_delta)
        _alignment(out, 'delta_early_motion', clean_delta, motion)
        _alignment(out, 'delta_denoise_convergence', clean_delta, convergence)
        _alignment(out, 'delta_world97', clean_delta, worlds[97])
        _alignment(out, 'delta_world165', clean_delta, worlds[165])
        _alignment(out, 'delta_world_contrast', clean_delta, world_delta)
        out['clean_delta_relative_motion'] = clean_delta.norm() / motion.norm().clamp_min(EPS)
        out['clean_delta_relative_convergence'] = clean_delta.norm() / convergence.norm().clamp_min(EPS)
        for budget in (97, 165):
            change = clean[budget][:, :8] - shared_clean[:, :8]
            _summary(out, f'clean{budget}_change', change)
            _alignment(out, f'refresh{budget}_world', refreshes[budget], worlds[budget])
            out[f'clean{budget}_left_grip_mean'] = clean[budget][:, :8, 6].mean()
            out[f'clean{budget}_right_grip_mean'] = clean[budget][:, :8, 13].mean()
        # Explicit coordinate/sign diagnostics; zero is a normalized coordinate,
        # not a calibrated grasp/open threshold.
        grip97, grip165 = clean[97][:, :8, GRIPPERS], clean[165][:, :8, GRIPPERS]
        out['grip_branch_sign_disagreement_fraction'] = ((grip97 * grip165) < 0).float().mean()
        out.update(clean_delta_tokens=clean_delta.clone(),
                   latent_update_delta_tokens=update_delta.clone(),
                   shared_clean8=shared_clean[:, :8].clone(),
                   early_motion_tokens=motion.clone(),
                   denoise_convergence_tokens=convergence.clone(),
                   clean97_tokens=clean[97][:, :8].clone(), clean165_tokens=clean[165][:, :8].clone(),
                   world97_tokens=worlds[97].clone(), world165_tokens=worlds[165].clone(),
                   world_contrast_tokens=world_delta.clone(),
                   refresh97_tokens=refreshes[97].clone(), refresh165_tokens=refreshes[165].clone())
        self.metadata['scalar_feature_names'] = sorted(k for k, v in out.items() if v.ndim == 0)
        self.metadata['causal_array_names'] = sorted(k for k, v in out.items() if v.ndim != 0)
        return {'features': out, 'states': branch_states}

    @torch.no_grad()
    def continue_to_end(self, branch, budget, args):
        """Continue only steps 3:10; completed action is diagnostic-only output."""
        if budget not in self.bank:
            raise ValueError('Budget must be 97 or 165')
        latents, cache = branch
        if len(cache) != 30:
            raise ValueError('Branch cache must contain thirty residuals')
        for step in range(3, 10):
            prepared = self._prepare(latents, step, args)
            pred, cache, _ = self._step(prepared, cache, self.bank[budget][step], args)
            latents = self.model.infer_action_scheduler.step(pred, args[7][step], latents)
        return latents
