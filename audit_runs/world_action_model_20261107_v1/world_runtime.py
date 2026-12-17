"""Whole-model action loop with actual world attention branch skipping.

This module changes only the mixed action/world self-attention operation. All
expert preparation, projections, modulation, post-block work, and Euler updates
follow the frozen residual runtime. World output AND log-partition are cached.
Call ``validate_inputs(args)`` outside CUDA Graph capture for each new state.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch
import torch.nn.functional as F


PARTITION_SOURCE = Path(__file__).resolve().parent.parent / "world_action_refresh_20261105_v1" / "partition_attention.py"
_spec = importlib.util.spec_from_file_location("_frozen_world_partition_20261105", PARTITION_SOURCE)
partition = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = partition
_spec.loader.exec_module(partition)

COUNT_KEYS = ("block", "joint", "world", "action", "world_cache_hit")


class WorldActionLoop:
    def __init__(self, model, mode="joint_no_mask", refresh_steps=(0, 2, 4, 6, 8, 9),
                 compiled=False, backend="flash", count=False):
        if mode not in ("joint_no_mask", "fresh_split", "world_cache"):
            raise ValueError(mode)
        if backend not in ("flash", "reference"):
            raise ValueError(backend)
        if compiled and count:
            raise ValueError("Execution counters are eager-only")
        refresh_steps = tuple(refresh_steps)
        if (not refresh_steps or refresh_steps != tuple(sorted(set(refresh_steps)))
                or refresh_steps[0] != 0 or refresh_steps[-1] != 9
                or any(not isinstance(t, int) or not 0 <= t < 10 for t in refresh_steps)):
            raise ValueError("Refresh steps must be sorted unique indices including step0 and terminal step9")
        self.model, self.mode = model, mode
        self.refresh_steps = refresh_steps
        self.compiled, self.backend, self.count = bool(compiled), backend, bool(count)
        self.counts = dict.fromkeys(COUNT_KEYS, 0)
        self.branch = partition.flash_branch if backend == "flash" else partition.reference_branch
        self.compile_options = {"triton.cudagraphs": False}
        self._validated = False
        fresh_choices = (True, False) if mode == "world_cache" else (True,)
        self.steps = {}
        for fresh in fresh_choices:
            fn = self.make_step(fresh)
            self.steps[fresh] = (torch.compile(fn, fullgraph=True, dynamic=False,
                                options=self.compile_options) if compiled else fn)

    def validate_inputs(self, args):
        """Validate mask values before any compiled/captured calls for this state.

        The all-visible condition is deliberately NOT read back during graph
        replay. A runner must invoke this method again when changing states.
        Validation never modifies the inputs or persists a world cache.
        """
        if len(args) != 8:
            raise ValueError("Expected native eight-element action-loop arguments")
        latents, context, context_mask, vk, vv, mask, ts, ds = args
        layers = self.model.mot.num_layers
        assert latents.ndim == 3 and len(vk) == len(vv) == layers
        assert len(ts) == len(ds) == 10
        assert mask.dtype == torch.bool and mask.ndim >= 2
        assert bool(mask.all().item()), "No-mask/split paths require every attention entry visible"
        assert mask.shape[-2:] == (latents.shape[1], vk[0].shape[1] + latents.shape[1])
        assert bool(torch.isfinite(ts).all().item()) and bool(torch.isfinite(ds).all().item())
        for key, value in zip(vk, vv):
            assert key.shape == value.shape and key.ndim == 3
            assert key.shape[0] == latents.shape[0]
            assert key.shape[-1] % self.model.mot.num_heads == 0
            assert key.device == value.device == latents.device
            assert key.dtype == value.dtype == latents.dtype
        if self.backend == "flash":
            assert latents.is_cuda and latents.dtype in (torch.float16, torch.bfloat16)
            assert "logsumexp" in str(torch.ops.aten._scaled_dot_product_flash_attention.default._schema)
        self._validated = True
        return dict(all_visible=True, layers=layers, action_tokens=int(latents.shape[1]),
                    world_tokens=int(vk[0].shape[1]), steps=10, backend=self.backend)

    def _mark(self, name):
        self.counts[name] += 1

    def make_step(self, refresh_world):
        model, mode = self.model, self.mode
        mot, expert = model.mot, model.action_expert
        branch, count = self.branch, self.count
        nheads = mot.num_heads

        def step(latents_action, timestep_action, context, context_mask,
                 video_cache_k, video_cache_v, action_attention_mask, world_outputs, world_lse):
            x, _t, t_mod, ctx, ctx_mask, freqs = expert.prepare(
                action_tokens=latents_action, timestep=timestep_action,
                context=context, context_mask=context_mask)
            updated_outputs, updated_lse = [], []
            for layer in range(mot.num_layers):
                block = expert.blocks[layer]
                q, k, v, residual_x, gate, shift, scale, mlp_gate, _ = mot._build_expert_attention_io(
                    expert=expert, block=block, x=x, freqs=freqs, t_mod=t_mod)
                if count:
                    self._mark("block")
                qh = partition.heads(q, nheads)
                if mode == "joint_no_mask":
                    if count:
                        self._mark("joint")
                    mixed = partition.tokens(F.scaled_dot_product_attention(
                        qh, partition.heads(torch.cat([video_cache_k[layer], k], dim=1), nheads),
                        partition.heads(torch.cat([video_cache_v[layer], v], dim=1), nheads),
                        attn_mask=None))
                    ov, zv = None, None
                else:
                    if refresh_world:
                        if count:
                            self._mark("world")
                        ov, zv = branch(qh, partition.heads(video_cache_k[layer], nheads),
                                        partition.heads(video_cache_v[layer], nheads))
                    else:
                        if count:
                            self._mark("world_cache_hit")
                        ov, zv = world_outputs[layer], world_lse[layer]
                    if count:
                        self._mark("action")
                    oa, za = branch(qh, partition.heads(k, nheads), partition.heads(v, nheads))
                    mixed = partition.tokens(partition.merge(ov, zv, oa, za, q.dtype))
                x = mot._apply_expert_post_block_tensor(block=block, residual_x=residual_x,
                    mixed_attn_out=mixed, gate_msa=gate, shift_mlp=shift, scale_mlp=scale,
                    gate_mlp=mlp_gate, context=ctx, context_mask=ctx_mask)
                updated_outputs.append(ov)
                updated_lse.append(zv)
            return expert.post(x), tuple(updated_outputs), tuple(updated_lse)
        return step

    def __call__(self, latents, context, context_mask, vk, vv, mask, ts, ds):
        if not self._validated:
            raise RuntimeError("Call validate_inputs(args) outside CUDA capture before executing")
        if self.count:
            self.counts = dict.fromkeys(COUNT_KEYS, 0)
        # Local variables ensure no state is shared between planning invocations.
        world_outputs = (None,) * self.model.mot.num_layers
        world_lse = (None,) * self.model.mot.num_layers
        for index, (t, delta) in enumerate(zip(ts, ds)):
            refresh = self.mode != "world_cache" or index in self.refresh_steps
            timestep = t.unsqueeze(0).to(dtype=latents.dtype, device=self.model.device)
            pred, world_outputs, world_lse = self.steps[refresh](
                latents_action=latents, timestep_action=timestep,
                context=context, context_mask=context_mask, video_cache_k=vk, video_cache_v=vv,
                action_attention_mask=mask, world_outputs=world_outputs, world_lse=world_lse)
            latents = self.model.infer_action_scheduler.step(pred, delta, latents)
        return latents
