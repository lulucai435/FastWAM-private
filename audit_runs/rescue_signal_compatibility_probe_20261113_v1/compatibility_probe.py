"""Same-layer current/history world matching after the actual budget fork.

Two native third-denoise branches cost two fresh blocks. Their next-step
layer-0 Q tensors are built with the same action weights and timestep, without
running another attention/post-block. Current and previous world K are both
layer 0. Compatibility here is an attention-score diagnostic, not an estimated
reward, success probability, or a predicted future world.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from branch_probe import BranchProbe
from spatial_probe import _layout


READOUT_NAMES = ('raw_scaled_dot', 'cosine')
SCOPE_NAMES = ('all', 'head', 'left', 'right')
EPS = 1e-12


class CompatibilityProbe:
    """Return {'features': flat tensors, 'metadata': JSON-serializable dict}.

    previous_args must contain the immediately preceding plan's owned layer-0
    K and world mask. The collector validates episode/input history. No previous
    action suffix, future frame, label, or current complete suffix is consumed.
    """

    def __init__(self, model, schedules=None, image_size=(384, 320)):
        self.model = model
        self.branch = BranchProbe(model, schedules=schedules)
        self.layout = _layout(model, image_size)
        self.heads = int(model.mot.num_heads)
        views = self.layout['views']
        self.scope_indices = [torch.arange(views.numel())] + [torch.where(views == i)[0] for i in range(3)]
        self.metadata = {
            'schema': 'same_layer_world_compatibility_v1',
            'readout_names': list(READOUT_NAMES), 'budget_order': [97, 165],
            'world_order': ['current', 'previous'], 'scope_names': list(SCOPE_NAMES),
            'grid_size': [self.layout['height'], self.layout['width']],
            'view_token_indices': {name: idx.tolist() for name, idx in zip(SCOPE_NAMES, self.scope_indices)},
            'view_token_counts': {name: idx.numel() for name, idx in zip(SCOPE_NAMES, self.scope_indices)},
            'num_heads': self.heads, 'query_tokens': 8,
            'common_prefix_fresh_blocks': 33,
            'actual_extra_postblock_calls': 2,
            'native_branch_step_zero_based': 2,
            'native_branch_fresh_layers': {'97': 7, '165': 29},
            'query_timestep_index': 3, 'query_layer': 0, 'world_key_layer': 0,
            'additional_query_io_builds': 2,
            'query_scope': 'actual next-step prepared branch state at layer0; query projection diagnostic, no layer0 fresh post-block',
            'raw_logits': 'native Q/K promoted to fp32, dot product divided by sqrt(head_dim)',
            'cosine_logits': 'per-head native Q/K promoted to fp32 and L2-normalized, cosine dot product at fixed temperature 1',
            'logmeanexp': 'per head/query and scope: logsumexp(logits) minus log(number of world tokens)',
            'margin_definition': 'M_b=mean_all_heads_and_eight_queries(L_current-L_previous), subtraction before averaging',
            'delta_definition': 'M_165 minus M_97',
            'pooling': 'all heads and queries with equal fixed weights; no head or view selection',
            'visibility': 'requires identical all-visible first-frame world layouts in current and previous inputs',
            'precision_diagnostic': 'identical native Q/K recomputed in float64 only for readout rounding; not a third candidate',
            'qk_matmuls': {'main_fp32': 8, 'identity_control_fp32': 8, 'swap_control_fp32': 8,
                           'same_native_qk_float64': 8, 'total': 32},
            'suffixes_executed': False, 'labels_used': False,
            'cost': 'two fresh branch blocks, two prepare/QKV projection builds, QK/logmeanexp controls and diagnostics; no free-readout claim',
            'limitations': ['A current-versus-previous key margin measures learned attention matching, not correctness or control value.',
                            'Spatial keys retain RoPE; comparisons use identical grid positions and the same layer.',
                            'Layer0 visual K is an observation encoding, not a denoised future prediction.',
                            'Native Q/K already contain model arithmetic rounding; float64 diagnoses only subsequent readout arithmetic.',
                            'Very small deltas may be comparable to fp32 subtraction/logmeanexp error.'],
        }

    def _check_world(self, args, name):
        key = args[3][0]
        n = self.layout['views'].numel()
        if key.ndim != 3 or key.shape[0] != 1 or key.shape[1] != n or key.shape[2] % self.heads:
            raise ValueError(f'{name} world K does not match the single-plan verified layout')
        mask = args[5][..., :8, :n]
        visible = mask if mask.dtype == torch.bool else mask == 0
        if not bool(visible.all()):
            raise ValueError(f'{name} must expose all current-frame world tokens under the same fixed geometry')
        return key

    def _readout(self, queries, current, previous, dtype=torch.float32, keep_logits=True):
        """Pure readout; no model call. Axes R,Budget,World,Head,Query,Scope."""
        dim = current.shape[-1] // self.heads
        def split(x):
            return x.to(dtype).reshape(1, x.shape[1], self.heads, dim).transpose(1, 2)[0]
        qs = [split(q) for q in queries]
        ks = [split(current), split(previous)]
        scopes = [idx.to(current.device) for idx in self.scope_indices]
        readouts, all_logits = [], []
        for normalized in (False, True):
            budgets, budget_logits = [], []
            for q in qs:
                worlds, world_logits = [], []
                for k in ks:
                    if normalized:
                        logits = torch.matmul(F.normalize(q, dim=-1, eps=EPS),
                                              F.normalize(k, dim=-1, eps=EPS).transpose(-1, -2))
                    else:
                        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dim)
                    summaries = [logits[..., idx].logsumexp(-1) - math.log(idx.numel()) for idx in scopes]
                    worlds.append(torch.stack(summaries, -1))
                    if keep_logits:
                        world_logits.append(logits)
                budgets.append(torch.stack(worlds))
                if keep_logits:
                    budget_logits.append(torch.stack(world_logits))
            readouts.append(torch.stack(budgets))
            if keep_logits:
                all_logits.append(torch.stack(budget_logits))
        per_head = torch.stack(readouts)
        pooled = per_head.mean((3, 4))
        margin = (per_head[:, :, 0] - per_head[:, :, 1]).mean((2, 3))
        result = dict(logmeanexp=pooled, logmeanexp_by_head_query=per_head,
                      margin=margin, delta=margin[:, 1] - margin[:, 0])
        if keep_logits:
            result['logits'] = torch.stack(all_logits)
        return result

    @torch.no_grad()
    def __call__(self, state, args, previous_args):
        if len(state) != 9 or len(args) != 8 or previous_args is None or len(previous_args) != 8:
            raise ValueError('Expected common33 state, current args and owned previous-plan args')
        current = self._check_world(args, 'Current')
        previous = self._check_world(previous_args, 'Previous')
        if current.shape != previous.shape or current.device != previous.device:
            raise ValueError('Current and previous K must have identical shape/device')
        scheduler = self.model.infer_action_scheduler
        x = state[1]
        for residual in state[6][3:]:
            x = x + residual
        pred1 = self.model.action_expert.post(x)
        third_input = scheduler.step(pred1, args[7][1], state[0])
        prepared = self.branch._prepare(third_input, 2, args)
        sigma = args[6][2].float() / float(scheduler.num_train_timesteps)
        latents, cleans, queries = {}, {}, []
        for budget in (97, 165):
            pred, _cache, _cap = self.branch._step(prepared, state[6], self.branch.bank[budget][2], args)
            latents[budget] = scheduler.step(pred, args[7][2], third_input)
            cleans[budget] = (third_input.float() - sigma * pred.float())[:, :8].clone()
            nx, _t, tm, _ctx, _cm, freqs = self.branch._prepare(latents[budget], 3, args)
            q, _k, _v, _rx, _gate, _shift, _scale, _mgate, _ = self.model.mot._build_expert_attention_io(
                expert=self.model.action_expert, block=self.model.action_expert.blocks[0],
                x=nx, freqs=freqs, t_mod=tm)
            queries.append(q[:, :8].clone())
        main = self._readout(queries, current, previous)
        identical = self._readout(queries, current, current, keep_logits=False)
        swapped = self._readout(queries, previous, current, keep_logits=False)
        precise = self._readout(queries, current, previous, dtype=torch.float64, keep_logits=False)
        identity_margin_error = identical['margin'].abs().max()
        identity_delta_error = identical['delta'].abs().max()
        swap_margin_error = (swapped['margin'] + main['margin']).abs().max()
        swap_delta_error = (swapped['delta'] + main['delta']).abs().max()
        identity_exact = bool(torch.count_nonzero(identical['margin']) == 0 and
                              torch.count_nonzero(identical['delta']) == 0)
        swap_exact = bool(torch.equal(swapped['margin'], -main['margin']) and
                          torch.equal(swapped['delta'], -main['delta']))
        if not identity_exact or not swap_exact:
            raise RuntimeError('Same-world zero and swapped-world sign readout controls must be exact')
        dim = current.shape[-1] // self.heads
        def heads(x):
            return x.float().reshape(1, x.shape[1], self.heads, dim).transpose(1, 2)[0]
        qh = torch.stack([heads(q) for q in queries])
        kh = torch.stack([heads(current), heads(previous)])
        qnorm, knorm = qh.norm(dim=-1), kh.norm(dim=-1)
        q_difference, k_difference = queries[1].float() - queries[0].float(), current.float() - previous.float()
        precision_error = main['delta'].double() - precise['delta']
        out = dict(
            compatibility_logmeanexp=main['logmeanexp'].clone(),
            compatibility_margin=main['margin'].clone(), compatibility_delta=main['delta'].clone(),
            logmeanexp_by_head_query=main['logmeanexp_by_head_query'].clone(),
            compatibility_logits=main['logits'].clone(),
            compatibility_margin_float64=precise['margin'].clone(),
            compatibility_delta_float64=precise['delta'].clone(),
            delta_fp32_minus_fp64=precision_error.clone(),
            delta_precision_relative_error=precision_error.abs() / precise['delta'].abs().clamp_min(EPS),
            q_norm_by_budget_head_query=qnorm.clone(), k_norm_by_world_head_token=knorm.clone(),
            q_norm_delta_by_head=(qnorm[1] - qnorm[0]).mean(-1),
            k_norm_delta_by_head=(knorm[0] - knorm[1]).mean(-1),
            q_pair_cosine_by_head_query=F.cosine_similarity(qh[0], qh[1], dim=-1, eps=EPS),
            k_pair_cosine_by_head_token=F.cosine_similarity(kh[0], kh[1], dim=-1, eps=EPS),
            q_element_difference_fraction=(queries[1] != queries[0]).float().mean(),
            q_rms_difference=q_difference.square().mean().sqrt(),
            k_element_difference_fraction=(current != previous).float().mean(),
            k_rms_difference=k_difference.square().mean().sqrt(),
            q_zero_norm_fraction=(qnorm <= EPS).float().mean(),
            k_zero_norm_fraction=(knorm <= EPS).float().mean(),
            identity_margin_max_abs=identity_margin_error.clone(), identity_delta_max_abs=identity_delta_error.clone(),
            swap_margin_error_max_abs=swap_margin_error.clone(), swap_delta_error_max_abs=swap_delta_error.clone(),
            identity_exact=torch.tensor(identity_exact, device=current.device),
            swap_exact=torch.tensor(swap_exact, device=current.device),
            baseline_clean97_tokens=cleans[97].clone(), baseline_clean165_tokens=cleans[165].clone(),
            baseline_budget_delta_tokens=(cleans[165] - cleans[97]).clone(),
            branch_latent_difference_tokens=(latents[165].float() - latents[97].float())[:, :8].clone())
        metadata = dict(self.metadata, head_dim=dim, identity_exact=identity_exact, swap_exact=swap_exact,
                        identity_margin_max_abs=float(identity_margin_error), identity_delta_max_abs=float(identity_delta_error),
                        swap_margin_error_max_abs=float(swap_margin_error), swap_delta_error_max_abs=float(swap_delta_error),
                        native_q_dtype=str(queries[0].dtype), native_k_dtype=str(current.dtype),
                        maximum_delta_fp32_fp64_abs_error=float(precision_error.abs().max()),
                        actual_fresh_calls_including_common33=35, output_tensor_names=sorted(out))
        return dict(features=out, metadata=metadata)
