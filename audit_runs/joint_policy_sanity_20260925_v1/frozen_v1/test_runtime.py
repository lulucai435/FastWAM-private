from contextlib import contextmanager
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from runtime import Adapter, Environment, tensor_hash


@pytest.mark.parametrize('method', ['baseline', 'joint'])
@pytest.mark.parametrize('bad', [None, 'keys', 'nfe', 'prefill', 'mask', 'noise'])
def test_boundary_adapter(monkeypatch, method, bad):
    @contextmanager
    def trace_calls(model, compiled):
        action = dict(key_shapes=[[1, 98, 3072]]*30, value_shapes=[[1, 98, 3072]]*30,
                      mask_shape=[32, 130])
        if bad == 'keys': action['key_shapes'] = [[1, 294, 3072]]*30
        if bad == 'mask': action['mask_shape'] = [32, 326]
        tokens = 294 if method == 'joint' else 98
        trace = dict(prefill=[dict(tokens=tokens, current_tokens=98, current_cannot_see_future=True,
                                 future_can_see_all=True)], action=[action]*(9 if bad == 'nfe' else 10))
        if bad == 'prefill': trace['prefill'].append(trace['prefill'][0])
        yield trace, [dict(video_context=torch.zeros(1, 3, 2))]
    monkeypatch.setitem(sys.modules, 'audit_one_pass_future_kv', SimpleNamespace(trace_calls=trace_calls))
    seen = []
    def infer(**kwargs):
        seen.append(kwargs)
        noise = torch.randn((1, 32, 7), generator=torch.Generator().manual_seed(43 if bad == 'noise' else 42))[0]
        return dict(action=torch.zeros(32, 7), sampling=dict(actual_nfe=10, initial_noise=noise))
    model = SimpleNamespace(infer_action=infer)
    def predict():
        model.infer_action(input_image=torch.zeros(1, 3, 2, 2), proprio=torch.zeros(7), prompt='test')
        return np.zeros((32, 7)), {}, None, None
    evaluator = SimpleNamespace(_predict_action_chunk=predict)
    adapter = Adapter(evaluator, model, method)
    adapter.environment = Environment(SimpleNamespace(step=lambda a: None))
    adapter.install()
    try:
        if bad:
            with pytest.raises(ValueError): evaluator._predict_action_chunk()
        else:
            evaluator._predict_action_chunk()
            assert len(adapter.plans) == 1
            assert (seen[0]['future_video_noise'] is None) == (method == 'baseline')
            for _ in range(16): adapter.environment.step(np.zeros(7))
            evaluator._predict_action_chunk()
            assert len(adapter.plans) == 2
            assert 'observation_sha256' not in adapter.plans[1]
    finally:
        adapter.restore()
    assert model.infer_action is infer


def test_environment_rejects_wrong_or_overlong_prefix():
    env = Environment(SimpleNamespace(step=lambda a: None))
    env.current = dict(execution_action=np.zeros((32, 7)).tolist(), executed_actions=[])
    with pytest.raises(ValueError): env.step(np.ones(7))
    for _ in range(16): env.step(np.zeros(7))
    with pytest.raises(ValueError): env.step(np.zeros(7))


def test_bf16_hash_and_rng_isolation():
    before = torch.get_rng_state().clone()
    Adapter(SimpleNamespace(_predict_action_chunk=None), SimpleNamespace(infer_action=None), 'joint')
    assert torch.equal(before, torch.get_rng_state())
    assert tensor_hash(torch.zeros(2, dtype=torch.bfloat16)) == tensor_hash(torch.zeros(2, dtype=torch.bfloat16))
    assert tensor_hash(torch.zeros(2)) != tensor_hash(torch.ones(2))
