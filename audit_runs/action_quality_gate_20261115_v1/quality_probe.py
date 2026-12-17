"""Cheap native feature pooling and a rollback-to-prefix 97/165 executor.

This module never recalculates attention to make a feature. It consumes native
hidden tensors and the already computed video V cache. The paired route first
finishes 97, then restores the thirty-block checkpoint and executes the high
suffix: 30 + 67 + 135 = 232 fresh action blocks. It is not a 165-block route.
"""
import json
from pathlib import Path

import torch

from runtime import ActionLoop


ROOT = Path(__file__).resolve().parent


def hidden_pool(value):
    """Two GPU float32 means: the executable eight tokens and all 32 tokens."""
    if value.ndim != 3 or tuple(value.shape[:2]) != (1, 32):
        raise ValueError(('Unexpected action hidden geometry', tuple(value.shape)))
    value = value.detach().float()
    return torch.stack((value[:, :8].mean(dim=(0, 1)), value.mean(dim=(0, 1))))


def world_pool(values):
    """Layer 9/19/29, head/left-wrist/right-wrist, native V token means."""
    if len(values) != 30:
        raise ValueError('Expected thirty video value caches')
    result = []
    for layer in (9, 19, 29):
        value = values[layer]
        if value.ndim != 3 or tuple(value.shape[:2]) != (1, 120):
            raise ValueError(('Expected 12 by 10 native video grid', tuple(value.shape)))
        grid = value.detach().float().reshape(1, 12, 10, value.shape[-1])
        result.append(torch.stack((grid[:, :8].mean(dim=(0, 1, 2)),
                                   grid[:, 8:, :5].mean(dim=(0, 1, 2)),
                                   grid[:, 8:, 5:].mean(dim=(0, 1, 2)))))
    return torch.stack(result)


class QualityRunner:
    """One prefill's native args can produce a low action and a high fallback.

The primary quality model may use recorded source actions if a compiled source
policy differs numerically from this eager executor. Such source labels do not
become labels of the replayed eager actions; the collector records that boundary.
"""
    def __init__(self, model, schedules_path=None):
        self.model = model
        path = Path(schedules_path) if schedules_path else ROOT / 'SCHEDULES.json'
        self.bank = {int(a['calls']): a for a in json.loads(path.read_text())['arms']}
        if set(self.bank) != {97, 165}:
            raise ValueError('The experiment requires exactly the frozen 97/165 schedules')
        for budget, arm in self.bank.items():
            mask = arm['mask']
            if len(mask) != 10 or any(len(row) != 30 for row in mask):
                raise ValueError('Unexpected schedule geometry')
            if any(mask[0]) or sum(not skip for row in mask for skip in row) != budget:
                raise ValueError('Both schedules must refresh the full first thirty blocks')
        self.loops = {b: ActionLoop(model, mask=a['mask'], compiled=False, observer=self._observe)
                      for b, a in self.bank.items()}
        self.references = {b: ActionLoop(model, mask=a['mask'], compiled=False)
                           for b, a in self.bank.items()}
        self.capture_features = True
        self.mode = 'pair'
        self.features = {}
        self.outputs = {}
        self.last = None
        self._phase = None
        self._calls = 0
        self._visits = 0

    def _observe(self, step, layer, before, after, residual, skip):
        expected_step, expected_layer = divmod(self._visits, 30)
        if self._phase != 'prefix':
            expected_step += 1
        if (step, layer) != (expected_step, expected_layer):
            raise AssertionError('Action block traversal changed')
        budget = 97 if self._phase in ('prefix', 'low') else 165
        if bool(skip) != bool(self.bank[budget]['mask'][step][layer]):
            raise AssertionError('Unexpected block freshness')
        self._visits += 1
        self._calls += int(not skip)
        if self.capture_features and layer == 29:
            if step == 0:
                self.features['prefix_hidden'] = hidden_pool(after)
            elif step == 9:
                self.features['hidden97' if self._phase == 'low' else 'hidden165'] = hidden_pool(after)

    def _start_phase(self, name):
        self._phase = name
        self._calls = self._visits = 0

    def _step(self, args, latents, cache, budget, step):
        _, context, context_mask, vk, vv, action_mask, ts, ds = args
        loop = self.loops[budget]
        loop.current_step = step
        timestep = ts[step].unsqueeze(0).to(device=latents.device, dtype=latents.dtype)
        pred, cache = loop.steps[loop.mask[step]](
            latents_action=latents, timestep_action=timestep, context=context,
            context_mask=context_mask, video_cache_k=vk, video_cache_v=vv,
            action_attention_mask=action_mask, cache=cache)
        return self.model.infer_action_scheduler.step(pred, ds[step], latents), cache

    def _suffix(self, args, latents, cache, budget):
        for step in range(1, 10):
            latents, cache = self._step(args, latents, cache, budget, step)
        if self._calls != budget - 30 or self._visits != 270:
            raise AssertionError(('Unexpected continuation cost', self._calls, self._visits))
        return latents

    @torch.inference_mode()
    def __call__(self, *args):
        if self.mode not in ('low', 'pair'):
            raise ValueError(self.mode)
        if tuple(args[0].shape) != (1, 32, 14) or tuple(args[6].shape) != (10,):
            raise ValueError('Unexpected native action geometry')
        self.features = {}
        self.outputs = {}
        if self.capture_features:
            self.features['world'] = world_pool(args[4])
        self._start_phase('prefix')
        checkpoint_latents, checkpoint_cache = self._step(args, args[0], [None] * 30, 97, 0)
        if self._calls != 30 or self._visits != 30:
            raise AssertionError('Shared prefix must execute exactly thirty fresh blocks')
        # Native ActionLoop creates a new cache list at each step and does not
        # mutate incoming latents/residuals. Keep this original checkpoint; never
        # feed the completed 97 path into the high suffix.
        self._start_phase('low')
        low = self._suffix(args, checkpoint_latents, checkpoint_cache, 97)
        self.outputs[97] = low
        if self.mode == 'pair':
            self._start_phase('high')
            high = self._suffix(args, checkpoint_latents, checkpoint_cache, 165)
            self.outputs[165] = high
        self.last = dict(mode=self.mode, shared_prefix_calls=30,
                         low_continuation_calls=67,
                         high_continuation_calls=135 if self.mode == 'pair' else 0,
                         total_fresh_action_blocks=232 if self.mode == 'pair' else 97,
                         extra_attention_readouts=0,
                         extra_transformer_blocks_for_features=0,
                         capture_features=bool(self.capture_features),
                         layer_indices_world=[9, 19, 29],
                         candidate_hidden_is_eager_replay=True)
        return low
