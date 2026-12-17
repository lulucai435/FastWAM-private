"""Experimental controls around the supplied, unchanged A/B selector."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from fastwam.models.wan22.ab_select import HeadKVSelector, QueryPrototypeCollector, _heads, _flat

MODES = ('full', 'random', 'A_shared', 'A', 'B_shared', 'B')
NULL_RMSE = 1e-5
NULL_MAX = 1e-4


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def tensor_hash(values):
    h = hashlib.sha256()
    for value in values:
        h.update(str((tuple(value.shape), str(value.dtype))).encode())
        h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def errors(reference, prediction):
    reference, prediction = np.asarray(reference, np.float64), np.asarray(prediction, np.float64)
    assert reference.shape == prediction.shape == (32, 7)
    assert np.isfinite(reference).all() and np.isfinite(prediction).all(), 'NaN/Inf in action'
    delta = prediction - reference
    return {'h32_rmse': float(np.sqrt(np.mean(delta ** 2))),
            'e10_rmse': float(np.sqrt(np.mean(delta[:10] ** 2))),
            'e10_max_abs': float(np.abs(delta[:10]).max()),
            'gripper_max_abs': float(np.abs(delta[:, 6]).max()),
            'e10_gripper_max_abs': float(np.abs(delta[:10, 6]).max())}


class CheckedCollector(QueryPrototypeCollector):
    def __init__(self):
        super().__init__(num_layers=30, heads=24, max_samples=256, samples_per_call=4, seed=3407)
        self.calls = [0] * 30
        self.shapes = {}

    def add(self, layer_idx, q_action):
        assert q_action.shape == (1, 32, 3072) and torch.isfinite(q_action).all()
        self.shapes[layer_idx] = list(q_action.shape)
        self.calls[layer_idx] += 1
        super().add(layer_idx, q_action)


@contextmanager
def dense_snapshots(model):
    """Observe original eager attention, saving real QKV for three layers."""
    import fastwam.models.wan22.mot as module
    original = module.flash_attention
    trace = {'calls': 0, 'shapes': {}, 'snapshots': {}}

    def observe(q, k, v, num_heads, ctx_mask=None, **kwargs):
        if q.shape[1] == 32:
            layer = trace['calls'] % 30
            trace['calls'] += 1
            assert q.shape == (1, 32, 3072) and k.shape == v.shape == (1, 130, 3072)
            assert num_heads == 24 and ctx_mask.shape == (32, 130)
            assert ctx_mask.dtype == torch.bool
            trace['shapes'][layer] = {'q': list(q.shape), 'k': list(k.shape), 'v': list(v.shape),
                                      'mask': list(ctx_mask.shape), 'video_tokens': 98, 'action_tokens': 32}
            if layer in (0, 15, 29) and layer not in trace['snapshots']:
                trace['snapshots'][layer] = {name: value.detach().cpu().clone() for name, value in
                                            [('q', q), ('k', k), ('v', v), ('mask', ctx_mask)]}
        return original(q=q, k=k, v=v, num_heads=num_heads, ctx_mask=ctx_mask, **kwargs)
    assert getattr(model.mot, '_ab_selector', None) is None
    module.flash_attention = observe
    try:
        yield trace
    finally:
        module.flash_attention = original


class CheckedSelector(HeadKVSelector):
    def __post_init__(self):
        super().__post_init__()
        self.prepare_calls = 0
        self.calls = [0] * 30
        self.shapes = {}
        self.timing = False
        self.cost = {'selection_ms': 0., 'gather_ms': 0., 'attention_ms': 0.}

    def prepare(self, video_k, video_v):
        self.prepare_calls += 1
        assert self.prepare_calls == 1, 'Selector must be fresh for every observation replay'
        assert len(video_k) == len(video_v) == 30
        for k, v in zip(video_k, video_v):
            assert k.shape == v.shape == (1, 98, 3072)
            assert torch.isfinite(k).all() and torch.isfinite(v).all(), 'NaN/Inf in video cache'
        if self.timing:
            torch.cuda.synchronize(); started = time.perf_counter()
        result = super().prepare(video_k, video_v)
        if self.timing:
            torch.cuda.synchronize(); self.cost['selection_ms'] = 1000 * (time.perf_counter() - started)
        count = 98 if self.mode == 'full' else self.keep
        for idx in result:
            assert idx.shape == (1, 24, count)
            assert (idx >= 0).all() and (idx < 98).all() and (idx.diff(dim=-1) > 0).all()
            if self.mode.endswith('_shared'):
                assert torch.equal(idx, idx[:, :1].expand_as(idx))
        self.frozen_indices = [x.clone() for x in result]
        self.mask_hash = tensor_hash(result)
        return result

    def attend(self, layer_idx, q_action, k_action, v_action, k_video, v_video, attention_mask=None):
        assert self.prepare_calls == 1 and torch.equal(self.indices[layer_idx], self.frozen_indices[layer_idx])
        assert q_action.shape == k_action.shape == v_action.shape == (1, 32, 3072)
        assert attention_mask is not None and attention_mask.dtype == torch.bool
        assert attention_mask.shape == (32, 130)
        self.calls[layer_idx] += 1
        assert self.calls[layer_idx] <= 10
        self.shapes[layer_idx] = {'q': list(q_action.shape), 'action_k': list(k_action.shape),
                                 'video_k': list(k_video.shape), 'selected_per_head': self.indices[layer_idx].shape[-1]}
        original = F.scaled_dot_product_attention
        count = self.indices[layer_idx].shape[-1]
        stamps = {}

        def checked(q, k, v, attn_mask=None, **kwargs):
            if self.timing:
                torch.cuda.synchronize(); stamps['gather_end'] = time.perf_counter()
            assert k.shape == v.shape == (1, 24, count + 32, 128)
            assert torch.equal(k[..., count:, :], _heads(k_action, 24))
            assert torch.equal(v[..., count:, :], _heads(v_action, 24))
            expected_action_mask = attention_mask[:, 98:][None, None].expand(1, 24, 32, 32)
            assert torch.equal(attn_mask[..., count:], expected_action_mask), 'Action mask changed'
            for head in range(24):
                allowed = attention_mask[:, self.indices[layer_idx][0, head]]
                assert torch.equal(attn_mask[0, head, :, :count], allowed), 'Original mask bypassed'
            assert attn_mask.any(dim=-1).all()
            if self.timing:
                torch.cuda.synchronize(); stamps['attention_start'] = time.perf_counter()
            output = original(q, k, v, attn_mask=attn_mask, **kwargs)
            if self.timing:
                torch.cuda.synchronize(); stamps['attention_end'] = time.perf_counter()
            return output

        F.scaled_dot_product_attention = checked
        try:
            if self.timing:
                torch.cuda.synchronize(); started = time.perf_counter()
            output = super().attend(layer_idx, q_action, k_action, v_action, k_video, v_video, attention_mask)
            if self.timing:
                torch.cuda.synchronize(); ended = time.perf_counter()
                self.cost['gather_ms'] += 1000 * ((stamps['gather_end'] - started) + (ended - stamps['attention_end']))
                self.cost['attention_ms'] += 1000 * (stamps['attention_end'] - stamps['attention_start'])
            return output
        finally:
            F.scaled_dot_product_attention = original

    def validate_complete(self):
        assert self.prepare_calls == 1 and self.calls == [10] * 30
        assert tensor_hash(self.indices) == self.mask_hash, 'Selection changed across denoising steps'


@torch.no_grad()
def validate_real_snapshots(snapshots, prototypes, keep):
    """Compare compact KV to dense original-mask intersection for real tensors."""
    rows = []
    for layer, raw in snapshots.items():
        q, k, v = (raw[name].to('cuda') for name in ('q', 'k', 'v'))
        mask = raw['mask'].to('cuda')
        for mode in MODES:
            selector = HeadKVSelector(mode=mode, keep=keep, num_heads=24, alpha=.5, seed=73519,
                                      prototypes=prototypes[layer:layer + 1] if mode.startswith('B') else None)
            idx = selector.prepare([k[:, :98]], [v[:, :98]])[0]
            dense_mask = mask[None, None].expand(1, 24, 32, 130).clone()
            selected = torch.zeros_like(dense_mask)
            selected[..., 98:] = True
            selected[..., :98].scatter_(-1, idx[:, :, None, :].expand(1, 24, 32, -1), True)
            dense_mask &= selected
            for dtype in (torch.float32, torch.bfloat16):
                qq, kk, vv = (x.to(dtype) for x in (q, k, v))
                compact = selector.attend(0, qq, kk[:, 98:], vv[:, 98:], kk[:, :98], vv[:, :98], mask)
                dense = _flat(F.scaled_dot_product_attention(_heads(qq, 24), _heads(kk, 24), _heads(vv, 24), attn_mask=dense_mask))
                delta = compact.float() - dense.float()
                relative = float(delta.norm() / dense.float().norm().clamp_min(1e-8))
                maximum = float(delta.abs().max())
                row = {'keep': keep, 'layer': layer, 'mode': mode, 'dtype': str(dtype), 'relative_l2': relative, 'max_abs': maximum}
                rows.append(row)
                if dtype == torch.float32:
                    assert torch.allclose(compact, dense, atol=1e-5, rtol=1e-5), row
                else:
                    assert relative <= .02 and maximum <= .25, row
    return rows
