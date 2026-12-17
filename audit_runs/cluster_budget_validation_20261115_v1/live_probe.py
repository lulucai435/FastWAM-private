"""Observational online feature collection for the frozen cluster rule.

Video Q/K/V are taken from the one normal current-frame prefill. Action Q/K
are taken from the first 30 fresh ACS blocks while those blocks also build
the residual cache used by the selected suffix. No second model pass is used.
"""
import importlib.util
import inspect
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent
FROZEN_SOURCES = {
    'video_probe': AUDITS / 'rescue_signal_video_qkv_20261114_v1/video_probe.py',
    'action_probe': AUDITS / 'rescue_signal_video_action_20261114_v1/action_probe.py',
}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_video = _load('_cluster_frozen_video_probe', FROZEN_SOURCES['video_probe'])
_action = _load('_cluster_frozen_action_probe', FROZEN_SOURCES['action_probe'])
VideoCapture = _video.VideoCapture
VideoProbe = _video.VideoProbe


class FirstStepCapture:
    """Observe exactly one eager ActionLoop first step and restore its hook.

This is intentionally separate from the earlier native-core wrapper: ACS's
first step is executed by ActionLoop.make_step so its residual cache survives.
The Q/K builder and attention arithmetic are otherwise the same native calls.
    """
    def __init__(self, model, world_keys, action_attention_mask):
        self.model = model
        self.world_keys = tuple(value.detach().clone() for value in world_keys)
        self.mask = action_attention_mask.detach().clone()
        self.rows = []
        self.active = False
        self.done = False

    def __enter__(self):
        if self.active or self.done:
            raise RuntimeError('Use a new first-step capture for each plan')
        mot, expert = self.model.mot, self.model.action_expert
        if len(self.world_keys) != 30 or int(mot.num_layers) != 30:
            raise ValueError('Expected the full thirty-layer action/video geometry')
        self.native_build = mot._build_expert_attention_io
        signature = inspect.signature(self.native_build)
        layer_ids = {id(block): index for index, block in enumerate(expert.blocks)}

        def build(*args, **kwargs):
            result = self.native_build(*args, **kwargs)
            bound = signature.bind(*args, **kwargs).arguments
            if bound['expert'] is expert:
                layer = layer_ids.get(id(bound['block']))
                if layer != len(self.rows):
                    raise RuntimeError('Expected exactly the first thirty native action layers')
                query, key = result[:2]
                if query.shape != key.shape or query.shape[:2] != (1, 32):
                    raise ValueError('Unexpected action Q/K geometry')
                self.rows.append((query[:, :8].detach().clone(), key.detach().clone()))
            return result

        self.active = True
        mot._build_expert_attention_io = build
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.model.mot._build_expert_attention_io = self.native_build
        self.active = False
        if exc_type is not None:
            return False
        if len(self.rows) != 30:
            raise RuntimeError('First-step action capture missed a layer')
        self.done = True
        return False

    @torch.no_grad()
    def readout(self):
        if not self.done or self.active:
            raise RuntimeError('Read attention only after a complete first action step')
        by_head, by_query = [], []
        for (query, action_key), world_key in zip(self.rows, self.world_keys):
            result = _action.attention_readout(query, action_key, world_key,
                                                self.mask, int(self.model.mot.num_heads))
            by_head.append(result['world_weights_by_head'])
            by_query.append(result['world_weights_by_query'])
        return dict(world_weights_by_head=torch.stack(by_head),
                    world_weights_by_query=torch.stack(by_query))


class LiveProbe:
    """The exact frozen video-map readout plus exact frozen action attention."""
    def __init__(self, model):
        self.model = model
        self.video_probe = VideoProbe(model)

    @torch.no_grad()
    def read(self, current_bank, previous_bank, action_capture):
        if previous_bank is None:
            raise ValueError('History missing: the router must use its configured cold start')
        video = self.video_probe(current_bank, previous_bank=previous_bank)
        if not video['metadata']['history_valid']:
            raise AssertionError('Natural history was not read')
        return video['features'], action_capture.readout()
