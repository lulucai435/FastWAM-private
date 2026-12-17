import torch
from test_future_prior_probe import tiny_model
from audit_one_pass_future_kv import trace_calls
from diagnostic_core import InstrumentedPrefill, compare_caches, caches_exact


@torch.no_grad()
def test_instrumentation_matches_real_core_eager(tiny_model):
    model, kwargs, _ = tiny_model
    traced = InstrumentedPrefill(model.mot)
    for noise in (None, torch.zeros(1, 4, 2, 4, 4)):
        with trace_calls(model, False) as (_, prepared):
            result = model.infer_action(**kwargs, future_video_noise=noise, return_video_probe_cache=True)
        ordinary = model.mot.prefill_video_cache_tensor(**prepared[0])
        actual = traced(**prepared[0])
        assert caches_exact(compare_caches(actual, ordinary, prepared[0]['video_tokens'].shape[1]))
        assert len(actual[2]) == 54
        assert actual[2]['00.input'].shape[1] == (4 if noise is None else 12)
        assert actual[2]['00.output'].shape == actual[2]['01.input'].shape
        assert caches_exact(compare_caches(actual, [result['video_probe_cache']['video_k'],
                                                   result['video_probe_cache']['video_v']], 4))


@torch.no_grad()
def test_fullgraph_capture_is_supported(tiny_model):
    model, kwargs, _ = tiny_model
    with trace_calls(model, False) as (_, prepared):
        model.infer_action(**kwargs, future_video_noise=torch.zeros(1, 4, 2, 4, 4))
    traced = InstrumentedPrefill(model.mot)
    captured = torch.compile(traced, backend='eager', fullgraph=True)
    a, b = traced(**prepared[0]), captured(**prepared[0])
    assert caches_exact(compare_caches(a, b, 12))
    assert all(torch.equal(a[2][k], b[2][k]) for k in a[2])
