"""Observe the first native action step and its reads of the current world.

Native hooks only clone Q/K and the actual joint mask; all attention readouts
run after the native forward has returned. They do not alter the model output
or execute additional DiT blocks. Raw Q/K are transient and never disk fields.
"""
from __future__ import annotations

import inspect
import math

import torch


EPS = 1e-12
WORLD_TOKENS = 120
ACTION_TOKENS = 32
QUERY_TOKENS = 8


def run_first_action_step(model, args):
    """Run exactly the native first 30-block step from captured prefill args.

``args`` is the unchanged eight-element input captured by adapt_infer/Capture.
This helper does not run another video prefill, scheduler update, or suffix.
For a no-op check, compare its return without hooks and inside ActionReadCapture
using torch.equal. A later completed action is not needed for this comparison.
    """
    if len(args) != 8 or args[0].shape != (1, ACTION_TOKENS, 14):
        raise ValueError('Expected the original eight captured action-loop inputs')
    if args[6].shape != (10,) or args[7].shape != (10,):
        raise ValueError('Expected the original ten-step schedule')
    timestep = args[6][0].unsqueeze(0).to(device=args[0].device, dtype=args[0].dtype)
    if not bool((timestep.float() == float(model.infer_action_scheduler.num_train_timesteps)).all()):
        raise ValueError('First-step action readout requires sigma=1, not a partial-noise restart')
    return model._denoise_action_with_video_cache(
        latents_action=args[0], timestep_action=timestep,
        context=args[1], context_mask=args[2], video_cache_k=args[3],
        video_cache_v=args[4], action_attention_mask=args[5])


def attention_readout(query, action_key, world_key, joint_mask, num_heads):
    """Pure FP32 attention readout of one layer's first eight action queries.

The normalization is joint over 120 world plus 32 action keys. Conditional
world weights are normalized separately for EACH head/query before any mean.
Masked world tokens remain exactly zero. The actual mask may be boolean or an
additive mask, in any shape broadcastable to native [1,H,32,152] attention.
    """
    if query.ndim != 3 or query.shape[:2] != (1, QUERY_TOKENS):
        raise ValueError('Expected only the first eight native action queries')
    if action_key.shape[:2] != (1, ACTION_TOKENS) or world_key.shape[:2] != (1, WORLD_TOKENS):
        raise ValueError('Expected 32 action keys and 120 first-frame world keys')
    if query.shape[-1] != action_key.shape[-1] or query.shape[-1] != world_key.shape[-1] or query.shape[-1] % num_heads:
        raise ValueError('Query/key channels must agree and split into native heads')
    if joint_mask.ndim < 2 or joint_mask.shape[-2:] != (ACTION_TOKENS, WORLD_TOKENS + ACTION_TOKENS):
        raise ValueError('Joint action mask must have query/key tail shape [32,152]')
    def split(value):
        return value.float().reshape(1, value.shape[1], num_heads, -1).transpose(1, 2)[0]
    q, ka, kw = map(split, (query, action_key, world_key))
    logits = torch.matmul(q, torch.cat((kw, ka), -2).transpose(-1, -2)) / math.sqrt(q.shape[-1])
    # Slice the query axis, not the world/key axis; retain all 152 keys.
    mask = torch.broadcast_to(joint_mask.to(device=query.device)[..., :QUERY_TOKENS, :],
                              (1, num_heads, QUERY_TOKENS, WORLD_TOKENS + ACTION_TOKENS))[0]
    if mask.dtype == torch.bool:
        visible = mask
        logits = logits.masked_fill(~visible, -torch.inf)
    else:
        if bool(torch.isnan(mask).any() or torch.isposinf(mask).any()):
            raise ValueError('Unsupported NaN/+inf additive attention mask')
        visible = ~torch.isneginf(mask)
        logits = logits + mask.float()
    if not bool(visible.any(-1).all()):
        raise ValueError('An action query has no visible key')
    if not bool(visible[..., :WORLD_TOKENS].any(-1).all()):
        raise ValueError('World-conditional readout is undefined when every world key is masked')
    attention = logits.softmax(-1)
    world = attention[..., :WORLD_TOKENS]
    world_mass = world.sum(-1)
    action_mass = attention[..., WORLD_TOKENS:].sum(-1)
    if not bool((world_mass > EPS).all()):
        raise FloatingPointError('World attention mass is too small for a reliable conditional distribution')
    conditional = world / world_mass.unsqueeze(-1)
    tiny = torch.finfo(attention.dtype).tiny
    entropy = -(attention * attention.clamp_min(tiny).log()).sum(-1)
    world_entropy = -(conditional * conditional.clamp_min(tiny).log()).sum(-1)
    joint_normalizer = visible.sum(-1).float().log().clamp_min(EPS)
    world_normalizer = visible[..., :WORLD_TOKENS].sum(-1).float().log().clamp_min(EPS)
    actual_mean = world.mean((0, 1))
    conditional_mean = conditional.mean((0, 1))
    return {
        'world_weights': actual_mean,
        'world_conditional_weights': conditional_mean,
        'world_weights_by_query': world.mean(0),
        'world_conditional_weights_by_query': conditional.mean(0),
        'world_weights_by_head': world.mean(1),
        'world_conditional_weights_by_head': conditional.mean(1),
        'world_mass': world_mass,
        'action_mass': action_mass,
        'joint_entropy': entropy / joint_normalizer,
        'world_conditional_entropy': world_entropy / world_normalizer,
        'query_norm': q.norm(dim=-1),
        'action_key_norm_mean': ka.norm(dim=-1).mean(-1),
        'world_key_norm_mean': kw.norm(dim=-1).mean(-1),
        'world_visible_mask': visible[..., :WORLD_TOKENS].clone(),
        'action_visible_mask': visible[..., WORLD_TOKENS:].clone(),
        'attention_row_sum_error': (attention.sum(-1) - 1).abs(),
        'world_mass_consistency_error': (actual_mean.sum() - world_mass.mean()).abs(),
        'conditional_sum_error': (conditional.sum(-1) - 1).abs(),
        'masked_world_weight_max': world.masked_select(~visible[..., :WORLD_TOKENS]).abs().max()
            if bool((~visible[..., :WORLD_TOKENS]).any()) else world.new_zeros(()),
    }


class ActionReadCapture:
    """Capture one native first action step, then call ``capture.readout()``.

Example: with ActionReadCapture(model) as capture:
             prediction = run_first_action_step(model, original_args)
         result = capture.readout()  # {'features': tensors, 'metadata': JSON}

Native model execution and readout timing can be measured separately. Hooks
return each original result object unchanged and restore all patched methods
on both success and failure. A new instance is required for every action step.
    """
    def __init__(self, model):
        self.model = model
        self._active = False
        self._done = False
        self._inside_denoise = False
        self._inside_core = False
        self._calls = 0
        self._cores = 0
        self._rows = []

    def __enter__(self):
        if self._active or self._done:
            raise RuntimeError('Use a fresh ActionReadCapture for each native first step')
        model, mot, expert = self.model, self.model.mot, self.model.action_expert
        if int(mot.num_layers) != 30 or len(expert.blocks) != 30:
            raise ValueError('Expected thirty Action-DiT blocks')
        if getattr(mot, '_ab_selector', None) is not None:
            raise ValueError('Action readout requires the original full native attention, without an AB selector')
        self._native_denoise = model._denoise_action_with_video_cache
        self._native_core = mot._forward_action_with_video_cache_tensor_core
        self._native_build = mot._build_expert_attention_io
        denoise_signature = inspect.signature(self._native_denoise)
        core_signature = inspect.signature(self._native_core)
        build_signature = inspect.signature(self._native_build)
        layer_ids = {id(block): i for i, block in enumerate(expert.blocks)}
        self._active = True

        def denoise(*args, **kwargs):
            if self._inside_denoise or self._calls:
                raise RuntimeError('Capture accepts only one native action denoising step')
            bound = denoise_signature.bind(*args, **kwargs).arguments
            timestep = bound['timestep_action']
            if timestep.shape != (1,) or not bool((timestep.float() == float(model.infer_action_scheduler.num_train_timesteps)).all()):
                raise ValueError('Only the first action denoising step at sigma=1 may be captured')
            self._timestep = timestep.detach().clone()
            self._calls += 1
            self._inside_denoise = True
            try:
                return self._native_denoise(*args, **kwargs)
            finally:
                self._inside_denoise = False

        def core(*args, **kwargs):
            if not self._inside_denoise or self._inside_core or self._cores:
                raise RuntimeError('Expected one original action core inside the native first step')
            bound = core_signature.bind(*args, **kwargs).arguments
            self._cores += 1
            if len(bound['video_cache_k']) != 30:
                raise ValueError('Expected the full thirty-layer native visual key bank')
            self._world_keys = tuple(key.detach().clone() for key in bound['video_cache_k'])
            self._mask = bound['action_attention_mask'].detach().clone()
            self._inside_core = True
            try:
                return self._native_core(*args, **kwargs)
            finally:
                self._inside_core = False

        def build(*args, **kwargs):
            result = self._native_build(*args, **kwargs)
            bound = build_signature.bind(*args, **kwargs).arguments
            if self._inside_core and bound['expert'] is expert:
                layer = layer_ids.get(id(bound['block']))
                if layer != len(self._rows):
                    raise RuntimeError('Action capture must follow the thirty native layers exactly once')
                query, key = result[:2]
                if query.shape != key.shape or query.ndim != 3 or query.shape[:2] != (1, ACTION_TOKENS):
                    raise ValueError('Expected a single 32-token native action sequence')
                self._rows.append((query[:, :QUERY_TOKENS].detach().clone(), key.detach().clone()))
            return result

        model._denoise_action_with_video_cache = denoise
        mot._forward_action_with_video_cache_tensor_core = core
        mot._build_expert_attention_io = build
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.model._denoise_action_with_video_cache = self._native_denoise
        self.model.mot._forward_action_with_video_cache_tensor_core = self._native_core
        self.model.mot._build_expert_attention_io = self._native_build
        self._active = False
        if exc_type is not None:
            return False
        if self._calls != 1 or self._cores != 1 or len(self._rows) != 30:
            raise RuntimeError('Capture did not observe exactly one complete first action step')
        self._done = True
        return False

    @torch.no_grad()
    def readout(self):
        if not self._done or self._active:
            raise RuntimeError('Call readout only after a successful native capture context')
        rows = [attention_readout(q, k, world, self._mask, int(self.model.mot.num_heads))
                for (q, k), world in zip(self._rows, self._world_keys)]
        features = {name: torch.stack([row[name] for row in rows]) for name in rows[0]}
        metadata = {
            'schema': 'first_action_step_world_read_v1',
            'num_layers': 30, 'num_heads': int(self.model.mot.num_heads),
            'query_tokens': QUERY_TOKENS, 'action_tokens': ACTION_TOKENS,
            'world_tokens': WORLD_TOKENS, 'joint_key_tokens': WORLD_TOKENS + ACTION_TOKENS,
            'head_dim': int(self._rows[0][0].shape[-1] // self.model.mot.num_heads),
            'native_dtype': str(self._rows[0][0].dtype),
            'native_timestep': float(self._timestep[0]), 'action_step_zero_based': 0,
            'native_mask_shape': list(self._mask.shape), 'native_mask_dtype': str(self._mask.dtype),
            'native_action_blocks': 30, 'extra_action_blocks_for_readout': 0,
            'hook_behavior': 'clone first8 action Q, full32 action K, full120 video K and actual joint mask; return all native result objects unchanged',
            'weights': 'FP32 softmax of native QK/sqrt(head_dim), joint over world120+action32 keys under the exact sliced native mask',
            'world_weights': 'mean over every head and first8 action query of joint-softmax world probabilities; sums to mean world mass',
            'world_conditional_weights': 'divide each head/query world probabilities by its own world mass, then average all heads/queries; sums to one',
            'conditional_mass_policy': 'raise if any first8 head/query has world mass <=1e-12; never fabricate a conditional distribution',
            'query_mask_slice': 'joint_mask[..., :8, :], retaining all 152 key columns',
            'raw_qk_saved': False, 'raw_v_captured': False,
            'readout_timing': 'all readout math occurs after native context exit, separately from capture/forward time',
            'output_tensor_names': sorted(features),
            'limitations': [
                'Readout probabilities are recomputed in FP32 from native Q/K; fused native SDPA does not expose its internal probabilities.',
                'Attention mass and conditional world weighting describe reads, not action correctness or the value of more computation.',
                'The first-step action state begins from policy noise; it is not a completed action proposal.',
                'Query/head conditional normalization is essential; normalizing the averaged world weights gives a different statistic.',
                'Cloning and pure readout have runtime cost despite adding no DiT block calls.',
            ],
        }
        return {'features': features, 'metadata': metadata}
