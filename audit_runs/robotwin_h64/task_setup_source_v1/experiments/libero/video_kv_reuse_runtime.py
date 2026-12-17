"""Offline-only instrumentation of released inference; never hooks an environment.

Only K/V tensors are substituted. The current infer_action call still computes
its VAE latents, text embeddings and proprio-conditioned action context.
"""
from __future__ import annotations

from dataclasses import dataclass
import functools
import hashlib
import time

import torch

from video_kv_reuse_audit import SAMPLERS, latent_drift


@dataclass(frozen=True)
class ObservationCache:
    key: tuple
    k: tuple[torch.Tensor, ...]
    v: tuple[torch.Tensor, ...]
    latent: torch.Tensor


class OfflineKVAdapter:
    def __init__(self, model, *, compiled=True):
        self.model, self.compiled = model, compiled
        self.original_infer = model.infer_action
        self.original_encode = model._encode_input_image_latents_tensor
        self.original_text = model.encode_prompt
        if compiled:
            if not hasattr(model, '_prefill_video_cache_compiled'):
                model._prefill_video_cache_compiled = torch.compile(
                    model.mot.prefill_video_cache_tensor, mode='reduce-overhead', fullgraph=True)
            if not hasattr(model, '_denoise_action_with_video_cache_compiled'):
                model._denoise_action_with_video_cache_compiled = torch.compile(
                    model._denoise_action_with_video_cache, mode='reduce-overhead', fullgraph=True)
            self.prefill_owner, self.prefill_name = model, '_prefill_video_cache_compiled'
            self.action_name = '_denoise_action_with_video_cache_compiled'
        else:
            self.prefill_owner, self.prefill_name = model.mot, 'prefill_video_cache_tensor'
            self.action_name = '_denoise_action_with_video_cache'
        self.original_prefill = getattr(self.prefill_owner, self.prefill_name)
        self.original_action = getattr(model, self.action_name)
        self.active = False

    def synchronize(self):
        if torch.device(self.model.device).type == 'cuda':
            torch.cuda.synchronize()

    def install(self):
        def encode(*args, **kwargs):
            assert self.active
            self.counts['vae'] += 1
            self.synchronize()
            start = time.perf_counter()
            z = self.original_encode(*args, **kwargs)
            self.synchronize()
            self.times['vae'] = time.perf_counter() - start
            self.z = z.detach()
            if self.previous_latent is not None:
                self.synchronize()
                start = time.perf_counter()
                self.drift = latent_drift(z, self.previous_latent)
                self.synchronize()
                self.times['drift'] = time.perf_counter() - start
            return z

        def text(*args, **kwargs):
            assert self.active
            self.counts['text'] += 1
            return self.original_text(*args, **kwargs)

        def prefill(*args, **kwargs):
            assert self.active
            self.counts['prefill_entry'] += 1
            self.synchronize()
            start = time.perf_counter()
            if self.replacement is None:
                self.counts['prefill_compute'] += 1
                result = self.original_prefill(*args, **kwargs)
            else:
                # No previous context, proprio, action, image or text is supplied.
                result = (list(self.replacement.k), list(self.replacement.v))
            self.synchronize()
            self.times['prefill_or_lookup'] = time.perf_counter() - start
            return result

        def action(*args, **kwargs):
            assert self.active and not args
            if self.counts['action'] == 0:
                self.first = {k: kwargs[k] for k in ('latents_action', 'timestep_action',
                              'context', 'context_mask', 'action_attention_mask',
                              'video_cache_k', 'video_cache_v')}
                self.synchronize()
                self.action_start = time.perf_counter()
            self.counts['action'] += 1
            result = self.original_action(**kwargs)
            if self.counts['action'] == self.nfe:
                self.synchronize()
                self.times['action'] = time.perf_counter() - self.action_start
            return result

        @functools.wraps(self.original_infer)
        def infer(*args, **kwargs):
            assert self.active and not args
            self.counts['inference'] += 1
            self.used_prompt = kwargs.get('prompt') is not None
            self.proprio = kwargs.get('proprio')
            self.prompt = kwargs.get('prompt')
            self.input_image = kwargs['input_image']
            # This wrapper only chooses the two prespecified offline samplers.
            kwargs.update(num_inference_steps=self.nfe, start_sigma=self.sigma,
                          action_prior=None if self.sigma == 1 else torch.zeros(32, 7),
                          seed=42, rand_device='cpu', sigma_shift=5,
                          compile_action_infer=self.compiled, return_sampling_metadata=True,
                          return_video_probe_cache=False)
            self.result = self.original_infer(**kwargs)
            return self.result

        self.model._encode_input_image_latents_tensor = encode
        self.model.encode_prompt = text
        setattr(self.prefill_owner, self.prefill_name, prefill)
        setattr(self.model, self.action_name, action)
        self.model.infer_action = infer

    def restore(self):
        self.model.infer_action = self.original_infer
        self.model._encode_input_image_latents_tensor = self.original_encode
        self.model.encode_prompt = self.original_text
        setattr(self.prefill_owner, self.prefill_name, self.original_prefill)
        setattr(self.model, self.action_name, self.original_action)

    def call(self, predict, *, key, sampler, replacement=None, previous_latent=None, warmup=False):
        """predict must execute one normal current-state prediction, no env steps.

        Fresh call: replacement=None, previous_latent=None. Deployment-shaped
        reuse call: replacement=old_cache, previous_latent=old_cache.latent.
        Same/wrong-KV controls may omit drift; their times are not reuse timing.
        """
        if self.active:
            raise RuntimeError('Nested inference')
        if previous_latent is not None and replacement is None:
            raise ValueError('Fresh path must not compute gate drift inside timing')
        self.nfe, self.sigma = SAMPLERS[sampler]
        self.replacement, self.previous_latent = replacement, previous_latent
        self.counts = dict(vae=0, text=0, prefill_entry=0, prefill_compute=0, action=0, inference=0)
        self.times, self.drift = {}, None
        self.first = self.result = self.z = self.proprio = None
        from torch._dynamo.utils import counters
        before = int(counters['stats'].get('unique_graphs', 0))
        rng_cpu = torch.get_rng_state().clone()
        rng_cuda = torch.cuda.get_rng_state().clone() if torch.device(self.model.device).type == 'cuda' else None
        self.active = True
        try:
            self.synchronize()
            start = time.perf_counter()
            predict()
            self.synchronize()
            self.times['planning'] = time.perf_counter() - start
        finally:
            self.active = False
        delta = int(counters['stats'].get('unique_graphs', 0)) - before
        rng_unchanged = torch.equal(rng_cpu, torch.get_rng_state()) and (
            rng_cuda is None or torch.equal(rng_cuda, torch.cuda.get_rng_state()))
        if not warmup and not rng_unchanged:
            raise ValueError('Global RNG changed during paired inference')
        if delta and not warmup:
            raise ValueError('Compilation occurred inside measured planning')
        expected = dict(vae=1, text=int(self.used_prompt), prefill_entry=1,
                        prefill_compute=int(replacement is None), action=self.nfe, inference=1)
        if self.counts != expected:
            raise ValueError(f'Unexpected inference calls: {self.counts} != {expected}')
        sampling = self.result['sampling']
        if (sampling['requested_nfe'], sampling['actual_nfe'], sampling['start_sigma']) != (self.nfe, self.nfe, self.sigma):
            raise ValueError('Sampler mismatch')
        noise = torch.randn((1, 32, 7), generator=torch.Generator(device='cpu').manual_seed(42))[0]
        assert torch.equal(sampling['initial_noise'].float().cpu(), noise)
        assert torch.equal(sampling['initial_flow_state'].float().cpu(), self.sigma * noise)
        expected_t, expected_d = self.model.infer_action_scheduler.build_inference_schedule(
            self.nfe, torch.device('cpu'), self.model.torch_dtype, shift_override=5, start_sigma=self.sigma)
        assert torch.equal(sampling['timesteps'].float().cpu(), expected_t.float())
        assert torch.equal(sampling['deltas'].float().cpu(), expected_d.float())
        assert self.result['action'].shape == (32, 7) and torch.isfinite(self.result['action']).all()
        # Own storage after stopping timers, before another compiled call.
        def own(t):
            return t.detach().clone()
        source_key = tuple(key) if replacement is None else replacement.key
        source_latent = self.z if replacement is None else replacement.latent
        cache = ObservationCache(source_key, tuple(own(v) for v in self.first['video_cache_k']),
                                 tuple(own(v) for v in self.first['video_cache_v']), own(source_latent))
        conditioning = {k: own(self.first[k]).cpu() for k in ('latents_action', 'timestep_action',
                       'context', 'context_mask', 'action_attention_mask')}
        conditioning['proprio'] = None if self.proprio is None else own(self.proprio).cpu()
        conditioning['input_image'] = own(self.input_image).cpu()
        return dict(action=own(self.result['action']).cpu(), sampling=sampling, cache=cache,
                    current_latent=own(self.z),
                    conditioning=conditioning, counts=self.counts.copy(), timing=self.times.copy(),
                    latent_drift=None if self.drift is None else self.drift.detach().cpu().tolist(),
                    compile_graphs_delta=delta, current_key=list(key),
                    rng_unchanged=bool(rng_unchanged),
                    prompt=self.prompt,
                    kv_source_key=list(key if replacement is None else replacement.key))


def verify_paired(fresh, candidate):
    """Checks direct current conditioning and the initial latent, not stale KV internals."""
    assert fresh['current_key'] == candidate['current_key']
    assert fresh['prompt'] == candidate['prompt']
    assert fresh['conditioning'].keys() == candidate['conditioning'].keys()
    for key, value in fresh['conditioning'].items():
        other = candidate['conditioning'][key]
        assert (other is None if value is None else torch.equal(value, other)), key
    for key in ('initial_noise', 'initial_flow_state', 'timesteps', 'deltas'):
        assert torch.equal(fresh['sampling'][key], candidate['sampling'][key]), key
    for key in ('requested_nfe', 'actual_nfe', 'start_sigma'):
        assert fresh['sampling'][key] == candidate['sampling'][key], key
    assert torch.equal(fresh['current_latent'], candidate['current_latent'])


def tensor_signature(value):
    if value is None:
        return None
    t = value.detach().cpu().contiguous()
    return dict(shape=list(t.shape), dtype=str(t.dtype),
                sha256=hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest())


def serializable_call(result):
    """Small durable trace; called outside timing, never saves text or KV for reuse."""
    sampling = {k: v.tolist() if isinstance(v, torch.Tensor) else v for k, v in result['sampling'].items()}
    return dict(action=result['action'].tolist(), sampling=sampling,
                conditioning={k: tensor_signature(v) for k, v in result['conditioning'].items()},
                current_latent=tensor_signature(result['current_latent']),
                current_key=result['current_key'], kv_source_key=result['kv_source_key'],
                counts=result['counts'], timing=result['timing'],
                latent_drift=result['latent_drift'], compile_graphs_delta=result['compile_graphs_delta'],
                rng_unchanged=result['rng_unchanged'], prompt=result['prompt'])
