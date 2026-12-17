"""Causal features at 33 executed blocks and exact eager-BF16 continuation.

The split follows the frozen global_dynamic_cache Segments implementation.
Its first full denoising step provides a coarse clean prediction; no later
candidate output or reference error is an input to the feature functions.
"""
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import time

import torch
import runtime

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'
SEGMENTS_SOURCE = ROOT.parent / 'global_dynamic_cache_20261025_v1/online_runtime.py'
assert Path(runtime.__file__).resolve() == BASE / 'runtime.py'
spec = importlib.util.spec_from_file_location('_frozen_budget_segments', SEGMENTS_SOURCE)
frozen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)

PROBE_NAMES = tuple(frozen.FEATURE_NAMES)
COARSE_NAMES = ('clean0_joint_step_rms8', 'clean0_joint_net_rms8',
                'clean0_joint_range_rms8', 'clean0_joint_temporal_std_rms8',
                'clean0_left_gripper_range8', 'clean0_right_gripper_range8',
                'clean0_left_gripper_net8', 'clean0_right_gripper_net8')
WORLD_NAMES = tuple(f'world_l{layer}_{kind}_{pool}_p{projection}'
                    for layer in (2, 14, 29) for kind in ('k', 'v')
                    for pool in ('quarter0_mean', 'quarter1_mean', 'quarter2_mean',
                                 'quarter3_mean', 'all_std') for projection in range(32))
FEATURE_NAMES = dict(feature_proprio=tuple(f'proprio_{i}' for i in range(14)),
                     feature_probe19=PROBE_NAMES, feature_coarse_motion=COARSE_NAMES,
                     feature_world960=WORLD_NAMES)
FEATURE_SCOPE = ('Available after step0 all30 blocks and step1 blocks0..2; '
                 'coarse_clean0 uses only step0 prediction. Motion describes '
                 'normalized-joint temporal amplitude, not physical XYZ, contact, '
                 'uncertainty, or a complete real-time gating system.')


def coarse_motion(clean0):
    assert clean0.shape == (1, 32, 14)
    actions = clean0[0, :8].float()
    joints = actions[:, [j for j in range(14) if j not in (6, 13)]]
    rms = lambda value: value.square().mean().sqrt()
    return torch.stack((rms(joints[1:] - joints[:-1]), rms(joints[-1] - joints[0]),
        rms(joints.amax(0) - joints.amin(0)), joints.var(0, unbiased=False).mean().sqrt(),
        actions[:, 6].amax() - actions[:, 6].amin(),
        actions[:, 13].amax() - actions[:, 13].amin(),
        actions[-1, 6] - actions[0, 6], actions[-1, 13] - actions[0, 13]))


def world_signal(vk, vv):
    """Frozen budget_indicators world_signal compression, with named columns."""
    parts = []
    for layer in (2, 14, 29):
        for cache in (vk, vv):
            tensor = cache[layer].float().reshape(-1, cache[layer].shape[-1])
            assert tensor.shape[0] >= 4 and tensor.shape[-1] >= 32
            index = torch.arange(tensor.shape[-1], device=tensor.device)
            sign = torch.where((index * 1103515245 + 12345) % 65537 < 32768, 1., -1.)
            columns, start = [], 0
            for channels in torch.tensor_split(tensor, 32, dim=-1):
                stop = start + channels.shape[-1]
                columns.append((channels * sign[start:stop]).sum(-1) / channels.shape[-1] ** .5)
                start = stop
            projected = torch.stack(columns, dim=-1)
            parts.extend(part.mean(0) for part in torch.tensor_split(projected, 4, dim=0))
            parts.append(projected.std(0, unbiased=False))
    result = torch.cat(parts)
    assert result.shape == (960,)
    return result


def clone_tree(value):
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, tuple):
        return tuple(clone_tree(item) for item in value)
    if isinstance(value, list):
        return [clone_tree(item) for item in value]
    assert value is None
    return None


class ExecutionCounter:
    """Count actual block callbacks, including the independently executed prefix."""
    def __init__(self, mask, prefix=None):
        self.mask = tuple(tuple(bool(x) for x in row) for row in mask)
        assert len(self.mask) == 10 and all(len(row) == 30 for row in self.mask)
        self.visits = 0 if prefix is None else prefix.visits
        self.calls = 0 if prefix is None else prefix.calls
        self.per_step = [0] * 10 if prefix is None else list(prefix.per_step)
        if prefix is not None:
            prefix.finish_prefix()

    def __call__(self, step, layer, before, after, residual, skip):
        assert (step, layer) == divmod(self.visits, 30)
        assert bool(skip) == self.mask[step][layer]
        self.visits += 1
        if not skip:
            self.calls += 1
            self.per_step[step] += 1

    def finish_prefix(self):
        assert self.visits == self.calls == 33
        assert self.per_step == [30, 3] + [0] * 8

    def finish(self):
        assert self.visits == 300
        assert self.calls == sum(not skip for row in self.mask for skip in row)
        return self.calls, list(self.per_step)


@dataclass
class PrefixState:
    continuation: tuple
    features: dict
    coarse_clean0: object
    counter: ExecutionCounter
    diagnostic_prefix_ms: float
    diagnostic_feature_ms: float


def synchronize(tensor):
    if tensor.device.type == 'cuda':
        torch.cuda.synchronize(tensor.device)


class FeatureSegments(frozen.Segments):
    """Eager split path, preserving the frozen block and scheduler operations."""
    def __init__(self, model):
        self.active_counter = None
        self.current_step = -1
        super().__init__(model, compiled=False)
        # Future make_step closures use this callback; the base all-fresh
        # factory closure made during construction is never executed here.
        self.factory.observer = self.observe

    def observe(self, step, layer, before, after, residual, skip):
        assert self.active_counter is not None
        self.active_counter(step, layer, before, after, residual, skip)

    def segment(self, start, end, row, observe=False):
        model, expert = self.model, self.model.action_expert
        mot = model.mot
        from fastwam.models.wan22.mot import flash_attention

        def run(x, t_mod, ctx, ctx_mask, freqs, vk, vv, mask, cache):
            updated, hidden, residuals = list(cache), [], []
            for layer in range(start, end):
                before = x
                if row[layer]:
                    residual = cache[layer]
                    x = x + residual
                else:
                    block = expert.blocks[layer]
                    q, k, v, residual_x, gate, shift, scale, mlp_gate, _ = mot._build_expert_attention_io(
                        expert=expert, block=block, x=x, freqs=freqs, t_mod=t_mod)
                    mixed = flash_attention(q=q, k=torch.cat([vk[layer], k], dim=1),
                        v=torch.cat([vv[layer], v], dim=1), num_heads=mot.num_heads,
                        ctx_mask=mask.to(device=q.device))
                    x = mot._apply_expert_post_block_tensor(block=block, residual_x=residual_x,
                        mixed_attn_out=mixed, gate_msa=gate, shift_mlp=shift, scale_mlp=scale,
                        gate_mlp=mlp_gate, context=ctx, context_mask=ctx_mask)
                    residual = x - before
                updated[layer] = residual
                self.observe(self.current_step, layer, before, x, residual, row[layer])
                if observe and layer < 3:
                    hidden.append(x)
                    residuals.append(residual)
            return x, tuple(updated), tuple(hidden), tuple(residuals)
        return run

    def prefix(self, latents, context, context_mask, vk, vv, mask, ts, ds, *, proprio):
        self.active_counter = ExecutionCounter([[False] * 30 for _ in range(10)])
        synchronize(latents)
        started = time.perf_counter()
        self.current_step = 0
        t0 = ts[0].unsqueeze(0).to(dtype=latents.dtype, device=self.model.device)
        pred, cache, h0, r0 = self.first(latents, context, context_mask, vk, vv, mask, t0)
        # Save the prediction available after the first full denoising step.
        clean0 = (latents.float() - ts[0].float() /
                  float(self.model.infer_action_scheduler.num_train_timesteps) * pred.float()).detach().clone()
        latents = self.model.infer_action_scheduler.step(pred, ds[0], latents)
        self.current_step = 1
        t1 = ts[1].unsqueeze(0).to(dtype=latents.dtype, device=self.model.device)
        x, tm, ctx, cm, freqs, cache, h1, r1 = self.second(latents, context, context_mask, vk, vv, mask, t1, cache)
        self.active_counter.finish_prefix()
        synchronize(latents)
        prefix_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        features = dict(feature_proprio=torch.as_tensor(proprio, device=latents.device).float().reshape(14),
            feature_probe19=frozen.metric_tensor(h0, r0, h1, r1),
            feature_coarse_motion=coarse_motion(clean0), feature_world960=world_signal(vk, vv))
        for name, names in FEATURE_NAMES.items():
            assert features[name].shape == (len(names),) and torch.isfinite(features[name]).all(), name
        synchronize(latents)
        feature_ms = (time.perf_counter() - started) * 1000
        state = PrefixState((latents, x, tm, ctx, cm, freqs, cache), features, clean0,
                            self.active_counter, prefix_ms, feature_ms)
        self.active_counter = None
        return state

    def continue_from(self, prefix, mask, context, context_mask, vk, vv, am, ts, ds):
        mask = runtime.validate_mask(mask)
        assert not any(mask[0]) and not any(mask[1][:3])
        self.active_counter = ExecutionCounter(mask, prefix.counter)
        latents, x, tm, ctx, cm, freqs, cache = clone_tree(prefix.continuation)
        self.current_step = self.factory.current_step = 1
        row = mask[1]
        if row not in self.tails:
            segment = self.segment(3, 30, row)
            self.tails[row] = segment
        x, cache, _, _ = self.tails[row](x, tm, ctx, cm, freqs, vk, vv, am, cache)
        pred = self.model.action_expert.post(x)
        latents = self.model.infer_action_scheduler.step(pred, ds[1], latents)
        for step in range(2, 10):
            self.current_step = self.factory.current_step = step
            row = mask[step]
            if row not in self.steps:
                self.steps[row] = self.factory.make_step(row)
            t = ts[step].unsqueeze(0).to(dtype=latents.dtype, device=self.model.device)
            pred, cache = self.steps[row](latents_action=latents, timestep_action=t,
                context=context, context_mask=context_mask, video_cache_k=vk, video_cache_v=vv,
                action_attention_mask=am, cache=cache)
            latents = self.model.infer_action_scheduler.step(pred, ds[step], latents)
        calls, per_step = self.active_counter.finish()
        self.active_counter = None
        return latents, calls, per_step


def feature_arrays(prefix):
    return {name: value.detach().float().cpu().numpy().copy() for name, value in prefix.features.items()}


def selector_features(arrays):
    import numpy as np
    return dict(input=arrays['feature_proprio'].copy(),
                prefix=np.concatenate([arrays['feature_probe19'], arrays['feature_coarse_motion']]),
                world=arrays['feature_world960'].copy(), motion=float(arrays['feature_coarse_motion'][0]))
