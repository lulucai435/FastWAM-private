"""Observation-local B_shared cache, with unchanged selection and SDPA math."""
import torch
import torch.nn.functional as F
from fastwam.models.wan22.ab_select import HeadKVSelector, _heads, _flat


class CachedBShared(HeadKVSelector):
    def __post_init__(self):
        super().__post_init__()
        if self.mode != 'B_shared':
            raise ValueError('This optimization is only for B_shared')
        self.buffers = []
        self.raw_buffers = []
        self.masks = []
        self.video_refs = []
        self.mask_refs = []
        self.prepare_calls = 0
        self.mask_builds = []
        self.calls = []

    @torch.no_grad()
    def prepare(self, video_k, video_v):
        # Rebuild every observation, even when a caller reuses this object.
        indices = super().prepare(video_k, video_v)
        self.buffers = []
        self.raw_buffers = []
        self.masks = [None] * len(indices)
        self.mask_refs = [None] * len(indices)
        self.video_refs = list(zip(video_k, video_v))
        self.mask_builds = [0] * len(indices)
        self.calls = [0] * len(indices)
        self.prepare_calls += 1
        for k, v, idx in zip(video_k, video_v, indices):
            b, _, channels = k.shape
            if b != 1:
                raise ValueError('Frozen RoboTwin performance experiment requires batch=1')
            # b_prototype(mode=B_shared) guarantees these indices for every head.
            selected = idx[0, 0]
            compact_k = k.index_select(1, selected)
            compact_v = v.index_select(1, selected)
            # Match Full's [B,S,H*D] layout: Action updates are contiguous copies.
            shape = (b, self.keep + 32, channels)
            kb, vb = k.new_empty(shape), v.new_empty(shape)
            kb[:, :self.keep].copy_(compact_k)
            vb[:, :self.keep].copy_(compact_v)
            self.raw_buffers.append((kb, vb))
            self.buffers.append((_heads(kb, self.num_heads), _heads(vb, self.num_heads)))
        return indices

    def attend(self, layer_idx, q_action, k_action, v_action, k_video, v_video, attention_mask=None):
        if self.indices is None or not self.buffers:
            raise RuntimeError('prepare must run after this observation prefill')
        if self.video_refs[layer_idx][0] is not k_video or self.video_refs[layer_idx][1] is not v_video:
            raise RuntimeError('Video cache changed without prepare')
        if q_action.shape[1] != 32 or k_action.shape != q_action.shape or v_action.shape != q_action.shape:
            raise ValueError('All 32 Action Q/K/V positions must be retained')
        sv = k_video.shape[1]
        if attention_mask is None or attention_mask.shape != (32, sv + 32) or attention_mask.dtype != torch.bool:
            raise ValueError('Original 2D action attention mask is required')
        if self.mask_refs[layer_idx] is not attention_mask:
            idx = self.indices[layer_idx][0, 0]
            m = attention_mask.to(q_action.device)
            compact = torch.cat((m[:, :sv].index_select(-1, idx), m[:, sv:]), -1)
            # Shared indices and original 2D mask imply the same mask for all heads.
            self.masks[layer_idx] = compact
            self.mask_refs[layer_idx] = attention_mask
            self.mask_builds[layer_idx] += 1
        kb, vb = self.buffers[layer_idx]
        # Only Action K/V vary between denoising steps. The video prefix stays put.
        raw_k, raw_v = self.raw_buffers[layer_idx]
        raw_k[:, self.keep:].copy_(k_action)
        raw_v[:, self.keep:].copy_(v_action)
        self.calls[layer_idx] += 1
        return _flat(F.scaled_dot_product_attention(_heads(q_action, self.num_heads), kb, vb,
                                                    attn_mask=self.masks[layer_idx]))
