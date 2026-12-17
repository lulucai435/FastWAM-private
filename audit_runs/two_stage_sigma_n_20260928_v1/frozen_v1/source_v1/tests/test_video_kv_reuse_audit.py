import json
from pathlib import Path
import sys
from types import MethodType

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'experiments/libero'), str(ROOT / 'src')]
from video_kv_reuse_audit import (SAMPLERS, action_errors, build_catalog, correlations,
                                  kv_drift, latent_drift, rho)
from video_kv_reuse_runtime import OfflineKVAdapter, verify_paired
from test_future_prior_probe import tiny_model


def test_real_frozen_dataset_all_transitions_and_failure_retained():
    c = build_catalog(ROOT / 'audit_runs/previous_action_refinement_20260922_v1/frozen_v1')
    assert len(c['states']) == 558 and len(c['transitions']) == 522
    assert c['failed_episodes'] == [['libero_10', 1, 2]]
    assert sum(not t['baseline_success'] for t in c['transitions']) == 69
    for t in c['transitions']:
        assert t['previous'][:3] == t['current'][:3]
        assert t['current'][3] == t['previous'][3] + 1
        assert t['wrong_donor'][:2] != t['current'][:2]


def test_drift_exact_formulas_and_zero_convention():
    a, b = torch.tensor([2., 4.]), torch.tensor([1., 2.])
    np.testing.assert_allclose(latent_drift(a, b), [np.sqrt(2.5), 1., 0.], atol=1e-7)
    np.testing.assert_allclose(latent_drift(b, a), [np.sqrt(2.5), .5, 0.], atol=1e-7)
    assert torch.equal(latent_drift(torch.zeros(2), torch.zeros(2)), torch.zeros(3))
    assert latent_drift(-b, b)[2] == 2
    with pytest.raises(ValueError):
        latent_drift(a, b[:1])


def test_kv_element_weighted_aggregate():
    old = ([torch.ones(2), torch.ones(4)], [torch.ones(2), torch.ones(4)])
    new = ([torch.ones(2)*2, torch.ones(4)*4], [torch.ones(2)*2, torch.ones(4)*4])
    d = kv_drift(new, old)
    assert len(d['layers']) == 2
    assert d['layers'][0]['l2'] == pytest.approx(1)
    assert d['layers'][1]['l2'] == pytest.approx(3)
    assert d['aggregate']['l2'] == pytest.approx(np.sqrt((4+8*9)/12))
    assert d['aggregate']['relative'] == pytest.approx(np.sqrt(76/12))
    assert d['aggregate']['elements'] == 12


def test_normalized_errors_prefixes_are_distinct():
    a, b = np.zeros((32, 7)), np.zeros((32, 7))
    a[4:10] = 1
    e = action_errors(a, b)
    assert e['k4'] == 0 and e['k10'] == pytest.approx(np.sqrt(.6))
    assert e['h32'] == pytest.approx(np.sqrt(6/32))
    with pytest.raises(ValueError):
        action_errors(a[:10], b[:10])


def test_task_demeaning_removes_between_task_confounding():
    x, y, task = [0, 1, 10, 11], [1, 0, 11, 10], ['a', 'a', 'b', 'b']
    c = correlations(x, y, task)
    assert c['pooled']['rho'] > 0
    assert c['task_demeaned']['rho'] == pytest.approx(-1)
    assert c['per_task']['a']['rho'] == pytest.approx(-1)
    assert rho([1, 1], [2, 3])['rho'] is None


@pytest.mark.parametrize('sampler', SAMPLERS)
def test_actual_tiny_dit_only_kv_is_substituted_and_same_cache_replays(tiny_model, sampler):
    model, kwargs, _ = tiny_model
    original_encode = model._encode_input_image_latents_tensor
    def encode(self, input_image, **kw):
        return original_encode(input_image=input_image, **kw) + input_image.mean()
    model._encode_input_image_latents_tensor = MethodType(encode, model)
    nfe, sigma = SAMPLERS[sampler]
    reference = model.infer_action(**dict(kwargs, num_inference_steps=nfe, start_sigma=sigma,
                                         sigma_shift=5,
                                         action_prior=None if sigma == 1 else torch.zeros(32, 7)))
    adapter = OfflineKVAdapter(model, compiled=False)
    adapter.install()
    rng = torch.get_rng_state().clone()
    try:
        old_kwargs = dict(kwargs, input_image=torch.ones_like(kwargs['input_image']),
                          proprio=kwargs['proprio'] + 3)
        old = adapter.call(lambda: model.infer_action(**old_kwargs), key=('a', 0, 0, 0), sampler=sampler)
        fresh = adapter.call(lambda: model.infer_action(**kwargs), key=('a', 0, 0, 1), sampler=sampler)
        assert torch.equal(fresh['action'], reference['action'])
        reused = adapter.call(lambda: model.infer_action(**kwargs), key=('a', 0, 0, 1), sampler=sampler,
                              replacement=old['cache'], previous_latent=old['cache'].latent)
        same = adapter.call(lambda: model.infer_action(**kwargs), key=('a', 0, 0, 1), sampler=sampler,
                            replacement=fresh['cache'])
        verify_paired(fresh, reused)
        verify_paired(fresh, same)
        assert torch.equal(fresh['action'], same['action'])
        assert not torch.equal(fresh['action'], reused['action'])
        assert fresh['counts']['prefill_compute'] == 1
        assert reused['counts']['prefill_compute'] == same['counts']['prefill_compute'] == 0
        assert fresh['counts']['action'] == reused['counts']['action'] == SAMPLERS[sampler][0]
        assert fresh['counts']['vae'] == reused['counts']['vae'] == same['counts']['vae'] == 1
        assert reused['latent_drift'][0] > 0
        assert torch.equal(reused['conditioning']['proprio'], kwargs['proprio'])
        assert not torch.equal(old['conditioning']['context'], reused['conditioning']['context'])
        assert reused['cache'].key == old['cache'].key
        for actual, expected in zip(reused['cache'].k, old['cache'].k):
            assert torch.equal(actual, expected) and actual.data_ptr() != expected.data_ptr()
        assert torch.equal(torch.get_rng_state(), rng)
        same['conditioning']['proprio'].add_(1)
        with pytest.raises(AssertionError):
            verify_paired(fresh, same)
    finally:
        adapter.restore()


def test_previous_kv_itself_can_encode_previous_proprio(tiny_model):
    model, kwargs, _ = tiny_model
    adapter = OfflineKVAdapter(model, compiled=False)
    adapter.install()
    try:
        first = adapter.call(lambda: model.infer_action(**kwargs), key=(0,), sampler='zero_n1_s050')
        other = dict(kwargs, proprio=kwargs['proprio'] + 4)
        second = adapter.call(lambda: model.infer_action(**other), key=(1,), sampler='zero_n1_s050')
        assert torch.equal(first['current_latent'], second['current_latent'])
        # Layer zero K/V precedes cross attention; later K/V follows it.
        assert torch.equal(first['cache'].k[0], second['cache'].k[0])
        assert not torch.equal(first['cache'].k[1], second['cache'].k[1])
    finally:
        adapter.restore()


def test_prompt_encoded_again_on_every_path(tiny_model):
    model, kwargs, _ = tiny_model
    calls = []
    def encode_prompt(prompt):
        calls.append(prompt)
        return kwargs['context'].clone(), kwargs['context_mask'].clone()
    model.encode_prompt = encode_prompt
    current = {k: v for k, v in kwargs.items() if k not in ('context', 'context_mask')}
    current['prompt'] = 'current instruction'
    adapter = OfflineKVAdapter(model, compiled=False)
    adapter.install()
    try:
        fresh = adapter.call(lambda: model.infer_action(**current), key=(0,), sampler='zero_n1_s050')
        replay = adapter.call(lambda: model.infer_action(**current), key=(0,), sampler='zero_n1_s050',
                              replacement=fresh['cache'], previous_latent=fresh['cache'].latent)
        verify_paired(fresh, replay)
        assert calls == ['current instruction', 'current instruction']
        assert fresh['counts']['text'] == replay['counts']['text'] == 1
        assert torch.equal(fresh['action'], replay['action'])
    finally:
        adapter.restore()
