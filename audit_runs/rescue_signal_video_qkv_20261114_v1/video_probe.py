"""Observational intrinsic Video-DiT Q/K/V capture and fixed video readouts.

Q/K are after native projection, QK normalization and RoPE; V is after its
native projection. This module never executes an action block or a model
forward. Capturing clones native tensors without changing returned objects.
Readouts cost attention/matrix arithmetic but no additional DiT block calls.
"""
from __future__ import annotations

import inspect
import math

import torch
import torch.nn.functional as F


EPS = 1e-12
STATIC_NAMES = ('entropy', 'value_dispersion')
HISTORY_NAMES = ('q_novelty', 'k_novelty', 'v_novelty', 'attention_js',
                 'routing_read_mismatch', 'content_read_mismatch', 'joint_read_mismatch')
BANDS = ((0, 10), (10, 20), (20, 30))


class VideoCapture:
    """``with VideoCapture(model) as c: infer(...)``; then read ``c.bank``.

Exactly one eager native video prefill with all thirty layers is required.
The bank owns q/k/v tuples, the actual video self-attention mask and context.
Both intercepted methods return their native result unchanged and are restored
even if inference fails. Full native Q/K/V banks are transient, not disk data.
    """

    def __init__(self, model):
        self.model = model
        self._rows = []
        self._bank = None
        self._active = False
        self._inside = False
        self._prefills = 0

    @property
    def bank(self):
        if self._bank is None or self._active:
            raise RuntimeError('Capture bank is available only after a successful context exit')
        return self._bank

    def __enter__(self):
        if self._active or self._bank is not None:
            raise RuntimeError('Use a new VideoCapture for each prefill')
        self._active = True
        mot, expert = self.model.mot, self.model.video_expert
        if int(mot.num_layers) != 30 or len(expert.blocks) != 30:
            raise ValueError('Expected thirty Video-DiT blocks')
        self._native_build = mot._build_expert_attention_io
        self._native_core = mot._prefill_video_cache_tensor_core
        core_signature = inspect.signature(self._native_core)
        build_signature = inspect.signature(self._native_build)
        layer_ids = {id(block): i for i, block in enumerate(expert.blocks)}

        def build(*args, **kwargs):
            result = self._native_build(*args, **kwargs)
            bound = build_signature.bind(*args, **kwargs).arguments
            if self._inside and bound['expert'] is expert:
                layer = layer_ids.get(id(bound['block']))
                if layer != len(self._rows):
                    raise RuntimeError('Video Q/K/V capture must follow native layer order exactly once')
                q, k, v = result[:3]
                if q.shape != k.shape or q.shape != v.shape or q.ndim != 3 or q.shape[:2] != (1, 120):
                    raise ValueError('Expected one observed frame with 120 native video tokens')
                self._rows.append(tuple(value.detach().clone() for value in (q, k, v)))
            return result

        def core(*args, **kwargs):
            if self._inside or self._prefills:
                raise RuntimeError('Expected exactly one native video prefill per capture')
            self._prefills += 1
            bound = core_signature.bind(*args, **kwargs).arguments
            self._mask = bound['video_attention_mask'].detach().clone()
            self._context = bound['video_context'].detach().clone()
            self._context_mask = bound['video_context_mask'].detach().clone()
            self._inside = True
            try:
                return self._native_core(*args, **kwargs)
            finally:
                self._inside = False

        mot._build_expert_attention_io = build
        mot._prefill_video_cache_tensor_core = core
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.model.mot._build_expert_attention_io = self._native_build
        self.model.mot._prefill_video_cache_tensor_core = self._native_core
        self._active = False
        if exc_type is not None:
            return False
        if self._prefills != 1 or len(self._rows) != 30:
            raise RuntimeError('Capture missed the eager thirty-layer video prefill')
        self._bank = {name: tuple(row[i] for row in self._rows)
                      for i, name in enumerate(('q', 'k', 'v'))}
        self._bank.update(mask=self._mask, context=self._context,
                          context_mask=self._context_mask)
        return False


class VideoProbe:
    def __init__(self, model):
        self.heads = int(model.mot.num_heads)
        if int(model.mot.num_layers) != 30:
            raise ValueError('Expected thirty Video-DiT layers')
        self.metadata = {
            'schema': 'intrinsic_video_qkv_v1',
            'static_names': list(STATIC_NAMES), 'history_names': list(HISTORY_NAMES),
            'bands': [list(pair) for pair in BANDS],
            'num_layers': 30, 'num_heads': self.heads, 'num_tokens': 120,
            'eps': EPS, 'extra_video_blocks_for_readout': 0,
            'extra_action_blocks_for_readout': 0,
            'intrinsic_qkv': 'video self-attention Q/K/V, not action queries reading visual keys',
            'qk_stage': 'native Q/K after learned normalization and RoPE',
            'v_stage': 'native value projection before video post-block',
            'attention': 'softmax(Q K^T/sqrt(head_dim)) using captured actual video mask; all 120 current-frame tokens must be visible',
            'entropy': 'mean_heads[-sum_keys(A log A)/log(120)] per patch, then mean patches/layers within fixed band',
            'value_dispersion': 'mean_heads[max(E_A||V||^2-||AV||^2,0)/max(E_A||V||^2,eps)] per query patch',
            'novelty': 'mean_heads[1-cos(current,previous)] for corresponding spatial tokens; identical native vectors explicitly have zero novelty',
            'attention_js': 'mean_heads JS(A_current,A_previous)/log(2), with corresponding spatial query/key indices',
            'current_read': 'B_current=A(Q_current,K_current)V_current',
            'routing_read': 'A(Q_current,K_previous)V_current',
            'content_read': 'A(Q_current,K_current)V_previous',
            'joint_read': 'A(Q_current,K_previous)V_previous',
            'mismatch_normalization': 'per layer RMS(B_current-B_variant) over all heads, query tokens and head dimensions divided by max(RMS(V_current),eps)',
            'mismatch_patch_storage': 'mean_squared difference across heads and head dimensions, before per-layer square root and normalization',
            'band_pooling': 'equal mean of the ten per-layer scores in each fixed band',
            'primary_families': ['value_dispersion', 'joint_read_mismatch'],
            'fixed_exploratory_families': [name for name in STATIC_NAMES + HISTORY_NAMES
                                          if name not in ('value_dispersion', 'joint_read_mismatch')],
            'natural_history': 'actual preceding plan image plus its actual proprio/prompt; candidate can reuse stored prior intrinsic video Q/K/V',
            'controlled_history': 'same previous image re-prefilled under current proprio/prompt; diagnostic only, not another candidate',
            'no_history': 'temporal fields are absent and history_valid is false; no artificial zero',
            'precision': 'native Q/K/V promoted to float32 for readouts; patch/layer summaries saved, CPU can recompute band means in float64',
            'cost': 'observational native tensor clones plus explicit attention/matrix readouts; zero extra DiT does not mean zero runtime overhead',
            'limitations': [
                'Entropy, value dispersion and temporal read changes are representations, not calibrated uncertainty, reward or computation value.',
                'Deeper video Q/K/V include text/proprio context through prior post-block cross-attention; actual-history changes mix image and context changes.',
                'Corresponding spatial-token comparisons include object/camera motion; no optical-flow correspondence is assumed.',
                'Current frame video self-attention does not read action tokens, and its activations are not future-world predictions.',
                'Routing/content replacements are independent contrasts and are not an exact additive decomposition of the joint contrast.',
                'All heads, patches and three depth bands are retained; outcome-based head/view/layer selection is not performed.',
                'Cosine interpretation is invalid for zero-norm heads; zero-norm fractions and denominators are preserved for checking.',
            ],
        }

    def _check(self, bank):
        for name in ('q', 'k', 'v'):
            if len(bank[name]) != 30:
                raise ValueError('Expected thirty captured layers')
        shape = bank['q'][0].shape
        if len(shape) != 3 or shape[:2] != (1, 120) or shape[-1] % self.heads:
            raise ValueError('Unexpected native video Q/K/V geometry')
        for name in ('q', 'k', 'v'):
            if any(value.shape != shape for value in bank[name]):
                raise ValueError('Every layer Q/K/V must share the expected geometry')
        mask = bank['mask']
        if mask.shape != (120, 120):
            raise ValueError('Expected the actual square 120-token video self-attention mask')
        visible = mask if mask.dtype == torch.bool else mask == 0
        if not bool(visible.all()):
            raise ValueError('This fixed single-frame probe requires all observed video tokens visible')
        return int(shape[-1] // self.heads)

    def _heads(self, tensor):
        return tensor.float().reshape(1, 120, self.heads, -1).transpose(1, 2)[0]

    @staticmethod
    def _attention(q, k):
        return (torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.shape[-1])).softmax(-1)

    @staticmethod
    def _norm_summary(qkv):
        rms = torch.stack([tensor.square().mean((0, 2)).sqrt() for tensor in qkv])
        zero = torch.stack([(tensor.norm(dim=-1) <= EPS).float().mean() for tensor in qkv])
        return rms, zero

    @staticmethod
    def _bands(layer_scores):
        return torch.stack([layer_scores[:, start:end].mean(-1) for start, end in BANDS], -1)

    def _history(self, current, previous, current_attention, current_read):
        q, k, v = current
        pq, pk, pv = previous
        pa = self._attention(pq, pk)
        cross = self._attention(q, pk)
        midpoint = 0.5 * (current_attention + pa)
        tiny = torch.finfo(current_attention.dtype).tiny
        js = 0.5 * (current_attention * (current_attention.clamp_min(tiny).log() - midpoint.clamp_min(tiny).log())
                    + pa * (pa.clamp_min(tiny).log() - midpoint.clamp_min(tiny).log())).sum(-1)
        novelty = []
        for now, old in zip(current, previous):
            cosine = F.cosine_similarity(now, old, dim=-1, eps=EPS).clamp(-1, 1)
            distance = 1.0 - cosine
            distance = torch.where((now == old).all(-1), torch.zeros_like(distance), distance)
            novelty.append(distance.mean(0))
        reads = (torch.matmul(cross, v), torch.matmul(current_attention, pv), torch.matmul(cross, pv))
        mismatch_mse = [(current_read - other).square().mean((0, 2)) for other in reads]
        patches = novelty + [js.mean(0) / math.log(2.0)] + mismatch_mse
        value_rms = v.square().mean().sqrt().clamp_min(EPS)
        layers = torch.stack([patch.mean() for patch in patches[:4]]
                             + [patch.mean().sqrt() / value_rms for patch in mismatch_mse])
        return patches, layers

    @torch.no_grad()
    def __call__(self, current_bank, previous_bank=None, controlled_previous_bank=None):
        head_dim = self._check(current_bank)
        if controlled_previous_bank is not None and previous_bank is None:
            raise ValueError('Controlled previous-image diagnostic requires a real previous plan')
        references = [('history_', previous_bank), ('controlled_history_', controlled_previous_bank)]
        for _, bank in references:
            if bank is None:
                continue
            if self._check(bank) != head_dim or not torch.equal(current_bank['mask'], bank['mask']):
                raise ValueError('Current and reference video geometries/masks must match exactly')
        if controlled_previous_bank is not None:
            for key in ('context', 'context_mask'):
                if not torch.equal(current_bank[key], controlled_previous_bank[key]):
                    raise ValueError('Controlled previous-image diagnostic changed current context')
        pieces = {name: [] for name in ('current_entropy_patch', 'current_dispersion_patch',
                                       'current_read_mse_patch', 'current_value_mse_patch',
                                       'current_attention_mean_head', 'current_qkv_rms_patch',
                                       'current_zero_norm_fraction', 'current_dispersion_min_unclamped')}
        patch_names = ('q_novelty_patch', 'k_novelty_patch', 'v_novelty_patch', 'attention_js_patch',
                       'routing_delta_mse_patch', 'content_delta_mse_patch', 'joint_delta_mse_patch')
        for prefix, bank in references:
            if bank is not None:
                pieces.update({prefix + name: [] for name in patch_names
                               + ('layer', 'reference_qkv_rms_patch', 'reference_zero_norm_fraction')})
        for layer in range(30):
            current = tuple(self._heads(current_bank[name][layer]) for name in ('q', 'k', 'v'))
            q, k, v = current
            attention = self._attention(q, k)
            read = torch.matmul(attention, v)
            tiny = torch.finfo(attention.dtype).tiny
            entropy = -(attention * attention.clamp_min(tiny).log()).sum(-1) / math.log(120.0)
            expected_energy = torch.matmul(attention, v.square().sum(-1, keepdim=True)).squeeze(-1)
            variance = expected_energy - read.square().sum(-1)
            dispersion = variance.clamp_min(0) / expected_energy.clamp_min(EPS)
            norm_rms, norm_zero = self._norm_summary(current)
            pieces['current_entropy_patch'].append(entropy.mean(0))
            pieces['current_dispersion_patch'].append(dispersion.mean(0))
            pieces['current_read_mse_patch'].append(read.square().mean((0, 2)))
            pieces['current_value_mse_patch'].append(v.square().mean((0, 2)))
            pieces['current_attention_mean_head'].append(attention.mean(0))
            pieces['current_qkv_rms_patch'].append(norm_rms)
            pieces['current_zero_norm_fraction'].append(norm_zero)
            pieces['current_dispersion_min_unclamped'].append(variance.min())
            for prefix, bank in references:
                if bank is None:
                    continue
                reference = tuple(self._heads(bank[name][layer]) for name in ('q', 'k', 'v'))
                patches, layer_scores = self._history(current, reference, attention, read)
                for name, patch in zip(patch_names, patches):
                    pieces[prefix + name].append(patch)
                pieces[prefix + 'layer'].append(layer_scores)
                rms, zero = self._norm_summary(reference)
                pieces[prefix + 'reference_qkv_rms_patch'].append(rms)
                pieces[prefix + 'reference_zero_norm_fraction'].append(zero)
        features = {name: torch.stack(values) for name, values in pieces.items()}
        features['current_qkv_rms_patch'] = features['current_qkv_rms_patch'].transpose(0, 1)
        features['current_zero_norm_fraction'] = features['current_zero_norm_fraction'].transpose(0, 1)
        features['static_layer'] = torch.stack([features['current_entropy_patch'].mean(-1),
                                               features['current_dispersion_patch'].mean(-1)])
        features['static_band'] = self._bands(features['static_layer'])
        for prefix, bank in references:
            if bank is None:
                continue
            features[prefix + 'layer'] = features[prefix + 'layer'].transpose(0, 1)
            features[prefix + 'band'] = self._bands(features[prefix + 'layer'])
            features[prefix + 'reference_qkv_rms_patch'] = features[prefix + 'reference_qkv_rms_patch'].transpose(0, 1)
            features[prefix + 'reference_zero_norm_fraction'] = features[prefix + 'reference_zero_norm_fraction'].transpose(0, 1)
        metadata = dict(self.metadata, head_dim=head_dim,
                        native_dtype=str(current_bank['q'][0].dtype),
                        history_valid=previous_bank is not None,
                        controlled_history_valid=controlled_previous_bank is not None,
                        actual_mask_all_visible=True,
                        output_tensor_names=sorted(features))
        if previous_bank is not None:
            metadata['natural_history_context_equal_current'] = all(
                torch.equal(current_bank[name], previous_bank[name]) for name in ('context', 'context_mask'))
        return {'features': features, 'metadata': metadata}

    @torch.no_grad()
    def identity_control(self, current_bank):
        result = self(current_bank, previous_bank=current_bank)
        features = result['features']
        maximum = float(features['history_layer'].abs().max())
        return {'identity_history_max_abs': maximum,
                'identity_history_exact_zero': maximum == 0.0,
                'extra_model_blocks': 0,
                'scope': 'same-bank pure-readout control, no evidence of task validity'}
