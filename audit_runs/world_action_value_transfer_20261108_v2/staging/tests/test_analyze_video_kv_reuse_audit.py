import copy
import inspect
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'experiments/libero'), str(ROOT / 'src')]
from analyze_video_kv_reuse_audit import render_report, summarize, verify_kv_statistics, verify_row
from video_kv_reuse_audit import SAMPLERS, kv_drift
from video_kv_reuse_runtime import OfflineKVAdapter, serializable_call, tensor_signature, verify_paired
from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from test_future_prior_probe import tiny_model


def synthetic_row(index=0, error=.02):
    current, previous, wrong = ['suite', index//6, index%3, index+1], ['suite', index//6, index%3, index], ['other', 0, 0, 0]
    row = dict(current=current, previous=previous, wrong_donor=wrong, baseline_success=True,
               observation_sha256='a'*64, latent_drift=dict(l2=.1+index*.01, relative=.2+index*.01, cosine=.03+index*.001),
               kv_drift=kv_drift(([torch.ones(2)*2], [torch.ones(2)*2]), ([torch.ones(2)], [torch.ones(2)])), samplers={})
    scheduler = WanContinuousFlowMatchScheduler()
    noise = torch.randn((1, 32, 7), generator=torch.Generator().manual_seed(42))[0]
    for method, (nfe, sigma) in SAMPLERS.items():
        t, d = scheduler.build_inference_schedule(nfe, torch.device('cpu'), torch.float32, shift_override=5, start_sigma=sigma)
        cond = dict(latents_action=tensor_signature((sigma*noise).unsqueeze(0)), timestep_action=tensor_signature(t[:1]),
                    context=tensor_signature(torch.zeros(1, 4, 8)), context_mask=tensor_signature(torch.ones(1, 4, dtype=torch.bool)),
                    action_attention_mask=tensor_signature(torch.ones(32, 36, dtype=torch.bool)),
                    proprio=tensor_signature(torch.ones(3)), input_image=tensor_signature(torch.zeros(1, 3, 16, 16)))
        calls = {}
        for mode in ('fresh', 'reuse', 'same', 'wrong'):
            action = np.full((32, 7), error if mode == 'reuse' else error*3 if mode == 'wrong' else 0.)
            timing = dict(vae=.01, prefill_or_lookup=.007 if mode == 'fresh' else .00001,
                          action=.04 if nfe == 10 else .004, planning=.08 if mode == 'fresh' else .07)
            if mode == 'reuse':
                timing['drift'] = .0002
            calls[mode] = dict(action=action.tolist(), prompt='instruction', current_key=current,
                kv_source_key=previous if mode == 'reuse' else wrong if mode == 'wrong' else current,
                conditioning=copy.deepcopy(cond), current_latent=tensor_signature(torch.ones(2)),
                counts=dict(vae=1, text=1, prefill_entry=1, prefill_compute=int(mode == 'fresh'), action=nfe, inference=1),
                timing=timing, latent_drift=list(row['latent_drift'].values()) if mode == 'reuse' else None,
                sampling=dict(initial_noise=noise.tolist(), initial_flow_state=(sigma*noise).tolist(),
                              timesteps=t.tolist(), deltas=d.tolist(), requested_nfe=nfe, actual_nfe=nfe, start_sigma=sigma),
                compile_graphs_delta=0, rng_unchanged=True)
        row['samplers'][method] = dict(calls=calls, order=['fresh', 'reuse', 'same', 'wrong'])
    transition = {k: row[k] for k in ('previous', 'current', 'wrong_donor', 'baseline_success')}
    state = dict(observation_sha256=row['observation_sha256'], expected=dict(normalized_action=np.zeros((32, 7)).tolist()))
    return row, transition, state


def validate(row, transition, state):
    verify_row(row, transition, state, layers=1, dtype=torch.float32, proprio=np.ones(3, dtype=np.float32), prompt='instruction')


def test_valid_record_and_report_all_requested_outputs():
    rows = []
    for i in range(12):
        row, t, s = synthetic_row(i, error=.001+i*.003)
        validate(row, t, s)
        rows.append(row)
    result = summarize(rows)
    text = render_report(result)
    for method in SAMPLERS:
        s = result['samplers'][method]
        assert s['wrong_control']['mean_error_ratio'] == pytest.approx(3)
        assert s['timing']['reduction_of_mean_percent'] == pytest.approx(12.5)
        assert s['errors']['same']['h32']['max'] == 0
        assert len(s['per_task']) == 2
    for phrase in ('Full N10', 'Zero N1', 'K4 RMSE', 'K10 RMSE', 'H32 RMSE', 'Task-demeaned',
                   'Per-task distributions', 'Wrong-KV', 'Same-KV', 'Synchronized', 'layer_00',
                   'No predictor or threshold', 'not a pure image-only'):
        assert phrase in text
    assert result['samplers']['full_n10']['fractions_below']['0.05'] == 1


@pytest.mark.parametrize('corruption', ['old_proprio', 'text_cache', 'hidden_prefill', 'extra_nfe',
                                      'wrong_key', 'same_error', 'compile', 'rng', 'noise', 'flow',
                                      'delta', 'timestep', 'prior_condition', 'missing_context',
                                      'stale_latent', 'wrong_prompt', 'nonfinite_timing', 'kv_stats'])
def test_reject_corrupt_record(corruption):
    row, transition, state = synthetic_row()
    call = row['samplers']['zero_n1_s050']['calls']['reuse']
    if corruption == 'old_proprio':
        call['conditioning']['proprio'] = tensor_signature(torch.zeros(3))
    elif corruption == 'text_cache': call['counts']['text'] = 0
    elif corruption == 'hidden_prefill': call['counts']['prefill_compute'] = 1
    elif corruption == 'extra_nfe': call['counts']['action'] = 2
    elif corruption == 'wrong_key': call['kv_source_key'] = row['current']
    elif corruption == 'same_error': row['samplers']['zero_n1_s050']['calls']['same']['action'][0][0] = .01
    elif corruption == 'compile': call['compile_graphs_delta'] = 1
    elif corruption == 'rng': call['rng_unchanged'] = False
    elif corruption == 'noise': call['sampling']['initial_noise'][0][0] += 1
    elif corruption == 'flow': call['sampling']['initial_flow_state'][0][0] += 1
    elif corruption == 'delta': call['sampling']['deltas'] = [-.1]
    elif corruption == 'timestep': call['sampling']['timesteps'] = [1000.]
    elif corruption == 'prior_condition': call['conditioning']['latents_action'] = tensor_signature(torch.zeros(1, 32, 7))
    elif corruption == 'missing_context': del call['conditioning']['context']
    elif corruption == 'stale_latent': call['current_latent'] = tensor_signature(torch.zeros(2))
    elif corruption == 'wrong_prompt': call['prompt'] = 'previous instruction'
    elif corruption == 'nonfinite_timing': call['timing']['planning'] = float('nan')
    elif corruption == 'kv_stats': row['kv_drift']['sufficient_statistics'][0]['delta_squared'] = -1
    with pytest.raises((AssertionError, ValueError)):
        validate(row, transition, state)


def test_no_posthoc_requirement_that_wrong_kv_must_be_worse():
    row, transition, state = synthetic_row()
    for method in SAMPLERS:
        row['samplers'][method]['calls']['wrong']['action'] = np.zeros((32, 7)).tolist()
    validate(row, transition, state)
    result = summarize([row])
    assert result['samplers']['full_n10']['wrong_control']['fraction_larger_than_previous'] == 0
    assert result['samplers']['full_n10']['latent_to_action']['l2']['pooled']['rho'] is None


def test_raw_statistics_reconstruct_every_kv_layer():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        a = ([torch.randn(2, 8), torch.randn(3, 8)], [torch.randn(2, 8), torch.randn(3, 8)])
        b = ([torch.randn(2, 8), torch.randn(3, 8)], [torch.randn(2, 8), torch.randn(3, 8)])
    verify_kv_statistics(kv_drift(a, b), layers=2)


def test_tiny_model_serialization_and_inference_signature(tiny_model):
    model, kwargs, _ = tiny_model
    original_signature = inspect.signature(model.infer_action)
    model.encode_prompt = lambda prompt: (kwargs['context'].clone(), kwargs['context_mask'].clone())
    current = {k: v for k, v in kwargs.items() if k not in ('context', 'context_mask')}
    current['prompt'] = 'current instruction'
    adapter = OfflineKVAdapter(model, compiled=False)
    adapter.install()
    try:
        assert inspect.signature(model.infer_action) == original_signature
        first = adapter.call(lambda: model.infer_action(**current), key=('task', 0, 0, 0), sampler='zero_n1_s050')
        second = adapter.call(lambda: model.infer_action(**current), key=('task', 0, 0, 0), sampler='zero_n1_s050', replacement=first['cache'])
        verify_paired(first, second)
        a, b = serializable_call(first), serializable_call(second)
        assert a['prompt'] == 'current instruction' and a['rng_unchanged']
        assert a['conditioning'] == b['conditioning']
        assert a['counts']['text'] == b['counts']['text'] == 1
    finally:
        adapter.restore()
