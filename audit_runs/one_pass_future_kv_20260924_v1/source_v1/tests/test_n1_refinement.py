from pathlib import Path
import sys
from types import SimpleNamespace
import copy
import hashlib
import json
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'experiments/libero'), str(ROOT / 'src')]
from n1_refinement import METHODS, METHOD_SPECS, N1Policy
from run_n1_refinement import N1RuntimeAdapter, TracedEnvironment
from analyze_n1_refinement import analyze, verify_episode, render_report
from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from test_future_prior_probe import tiny_model


def fake(plan, value=1, dtype=torch.float32):
    noise = torch.randn((1, 32, 7), generator=torch.Generator().manual_seed(42))[0]
    flow = noise if plan.prior is None else (1 - plan.start_sigma) * plan.prior + plan.start_sigma * noise
    scheduler = WanContinuousFlowMatchScheduler()
    t, d = scheduler.build_inference_schedule(plan.nfe, torch.device('cpu'), dtype,
                                              shift_override=5, start_sigma=plan.start_sigma)
    return dict(action=torch.full((32, 7), float(value)), sampling=dict(
        initial_noise=noise, initial_flow_state=flow, requested_nfe=plan.nfe,
        actual_nfe=plan.nfe, start_sigma=plan.start_sigma, timesteps=t.float(), deltas=d.float()))


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_exact_n1_schedule_initialization_tail_and_reset(method, dtype):
    p, scheduler = N1Policy(method), WanContinuousFlowMatchScheduler()
    for index in range(4):
        plan = p.begin_plan(0 if index == 0 else 10)
        result = fake(plan, value=index + 1, dtype=dtype)
        row = p.accept(result, scheduler, schedule_dtype=dtype)
        if index == 0:
            assert plan.nfe == 10 and plan.start_sigma == 1 and plan.prior is None
        else:
            sigma, previous = METHOD_SPECS[method]
            assert plan.nfe == 1 and plan.start_sigma == sigma
            assert len(row['timesteps']) == len(row['deltas']) == 1
            assert row['deltas'] == [-sigma]  # full interval, NOT first N10 delta
            assert row['ideal_sigma_nodes'] == [sigma, 0.]
            assert row['quantized_delta_sum_endpoint'] == 0
            assert torch.count_nonzero(plan.prior[22:]) == 0
            assert torch.equal(plan.prior[:22], torch.full((22, 7), float(index if previous else 0)))
            expected = (1 - sigma) * plan.prior + sigma * result['sampling']['initial_noise']
            assert torch.equal(torch.tensor(row['initial_flow_state']), expected)
        result['action'].fill_(-999)  # own storage must not alias returned model tensor
    p.reset()
    assert p.previous is None and p.begin_plan(0).nfe == 10


@pytest.mark.parametrize('method', METHODS)
def test_real_tiny_model_counts_10_plus_1_plus_1_and_no_teacher(tiny_model, method):
    model, kwargs, vae_calls = tiny_model
    policy = N1Policy(method)
    before = torch.get_rng_state().clone()
    calls = []
    handle = model.action_expert.blocks[0].self_attn.q.register_forward_hook(lambda *args: calls.append(1))
    try:
        for index in range(3):
            spec = policy.begin_plan(0 if index == 0 else 10)
            result = model.infer_action(**dict(kwargs, **spec.overrides()))
            assert 'video' not in result and 'video_probe_cache' not in result
            policy.accept(result, model.infer_action_scheduler, schedule_dtype=model.torch_dtype)
    finally:
        handle.remove()
    assert len(calls) == 12 and len(vae_calls) == 3
    assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('corruption', ['nfe', 'noise', 'flow', 'delta', 'timestep'])
def test_reject_invalid_sampler_contract(method, corruption):
    p, scheduler = N1Policy(method), WanContinuousFlowMatchScheduler()
    p.accept(fake(p.begin_plan(0)), scheduler, schedule_dtype=torch.float32)
    result = fake(p.begin_plan(10))
    key = dict(nfe='actual_nfe', noise='initial_noise', flow='initial_flow_state',
               delta='deltas', timestep='timesteps')[corruption]
    result['sampling'][key] += 1
    with pytest.raises(ValueError):
        p.accept(result, scheduler, schedule_dtype=torch.float32)


@pytest.mark.parametrize('executed', [0, 9, 11, 20])
def test_no_gating_or_replan_skip(executed):
    p, scheduler = N1Policy(METHODS[-1]), WanContinuousFlowMatchScheduler()
    p.accept(fake(p.begin_plan(0)), scheduler, schedule_dtype=torch.float32)
    with pytest.raises(ValueError, match='exactly ten'):
        p.begin_plan(executed)


@pytest.mark.parametrize('method', METHODS)
def test_runtime_adapter_execution_nfe_and_episode_reset(monkeypatch, method):
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    class Model:
        torch_dtype = torch.float32
        infer_action_scheduler = WanContinuousFlowMatchScheduler()
        def __init__(self):
            self.calls = []
            self._denoise_action_with_video_cache_compiled = lambda: None
        def infer_action(self, **kwargs):
            self.calls.append(kwargs)
            for _ in range(kwargs['num_inference_steps']):
                self._denoise_action_with_video_cache_compiled()
            return fake(SimpleNamespace(nfe=kwargs['num_inference_steps'], start_sigma=kwargs['start_sigma'],
                                        prior=kwargs['action_prior']), value=len(self.calls))
    model = Model()
    def predict():
        return model.infer_action(seed=42)['action'].numpy(), {}, None, None
    evaluator = SimpleNamespace(_predict_action_chunk=predict)
    adapter = N1RuntimeAdapter(evaluator, model, None, None)
    adapter.install()
    try:
        env = TracedEnvironment(SimpleNamespace(step=lambda action: ({}, 0, False, {})))
        adapter.start_episode(method, env, dict(bootstrap_normalized_action=np.ones((32, 7))))
        for _ in range(3):
            action, *_ = evaluator._predict_action_chunk()
            for row in action[:10]:
                env.step(row.tolist())
        assert [p['nfe'] for p in adapter.plans] == [10, 1, 1]
        assert [p['env_step'] for p in adapter.plans] == [30, 40, 50]
        assert all(0 < p['action_seconds'] <= p['planning_seconds'] for p in adapter.plans)
        assert len(model.calls) == 3
        assert all(not p['return_video_probe_cache'] for p in model.calls)
        adapter.start_episode(method, TracedEnvironment(SimpleNamespace()),
                              dict(bootstrap_normalized_action=np.full((32, 7), 4.)))
        evaluator._predict_action_chunk()
        assert model.calls[-1]['num_inference_steps'] == 10
    finally:
        adapter.restore()
    assert evaluator._predict_action_chunk is predict


def synthetic(method, suite, task, episode):
    p, scheduler = N1Policy(method), WanContinuousFlowMatchScheduler()
    rows = []
    for index in range(2):
        row = p.accept(fake(p.begin_plan(0 if index == 0 else 10), index + 1), scheduler,
                       schedule_dtype=torch.float32)
        row.update(env_step=30 + index * 10, planning_seconds=.1 if index == 0 else .05,
                   action_seconds=.02, compile_graphs_delta=0, historical_bootstrap_rmse=0.,
                   execution_action=[[0.] * 7] * 32, executed_actions=[[0.] * 7] * 10)
        rows.append(row)
    return dict(method=method, suite=suite, task=task, episode=episode, initial_state=[1.],
                complete=True, success=True, termination_reason='success', control_steps=20,
                plans=rows, source_sha256='fixture')


def test_all_144_episodes_reuse_existing_times_no_baseline_replay(tmp_path):
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return hashlib.sha256(path.read_bytes()).hexdigest()
    inputs = tmp_path / 'BASELINE_INPUTS.json'
    baseline = [dict(suite=s, task=t, episode=e, initial_state=[1.],
                     bootstrap_normalized_action=np.ones((32, 7)).tolist())
                for s in ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
                for t in range(3) for e in range(3)]
    inputs_sha = write(inputs, dict(episodes=baseline))
    existing_sha = write(tmp_path / 'EXISTING_RESULTS.json', dict(baseline=dict(total_measured_model_seconds=47.)))
    runtime = dict(inputs_sha256=inputs_sha, existing_results_sha256=existing_sha, methods=list(METHODS),
                   episodes_per_method=36, future_probes=0, future_rgb_decodes=0, per_state_n10_teachers=0,
                   baseline_environment_reruns=0, baseline_offline_replays=0, source_sha256='fixture')
    runtime_sha = write(tmp_path / 'runtime.json', runtime)
    inventory = []
    for method in METHODS:
        for b in baseline:
            episode = synthetic(method, b['suite'], b['task'], b['episode'])
            file = f'{method}/{b["suite"]}/{b["task"]}/{b["episode"]}.json'
            digest = write(tmp_path / file, episode)
            inventory.append(dict(file=file, sha256=digest, success=True, action_nfe=11))
    marker = dict(episodes=inventory, methods=list(METHODS), runtime_sha256=runtime_sha)
    write(tmp_path / 'COLLECTION_COMPLETE.json', marker)
    report = analyze(tmp_path, inputs)
    for m in report['methods'].values():
        assert m['successes'] == m['episodes'] == m['bootstrap_calls'] == 36
        assert m['planner_calls'] == 72 and m['action_nfe'] == 396
        assert m['total_measured_model_seconds'] == pytest.approx(5.4)
        assert m['total_inference_speedup'] == pytest.approx(47 / 5.4)
        assert m['total_inference_time_reduction'] == pytest.approx(1 - 5.4 / 47)
        assert m['steady_planning']['mean_s'] == pytest.approx(.05)
    assert report['paired_prior_attribution']['s075']['both_success'] == 36
    assert report['paired_prior_attribution']['s050']['previous_only_success_examples'] == []
    displayed = copy.deepcopy(report)
    displayed['baseline'].update(successes=35, replay_planning=dict(mean_s=.084))
    displayed['existing']['methods'] = {'zero_prior_n2': copy.deepcopy(report['methods'][METHODS[0]])}
    markdown = render_report(displayed)
    primary = markdown.split('## Main comparison')[1].split('## Per-method inference accounting')[0]
    assert len([line for line in primary.splitlines() if line.startswith('|')]) == 8
    assert 'Existing Full N10' in primary and 'Existing Zero N2' in primary
    assert 's075: discordant episodes' in markdown and 's050: discordant episodes' in markdown
    # Explicitly reject any attempt to rerun the old baselines.
    runtime['baseline_offline_replays'] = 1
    marker['runtime_sha256'] = write(tmp_path / 'runtime.json', runtime)
    write(tmp_path / 'COLLECTION_COMPLETE.json', marker)
    with pytest.raises(AssertionError):
        analyze(tmp_path, inputs)


@pytest.mark.parametrize('corruption', ['tail', 'padding', 'compile', 'prefix', 'early_failure'])
def test_analyzer_rejects_bad_episode(corruption):
    ep = synthetic(METHODS[-1], 'libero_spatial', 0, 0)
    if corruption == 'tail': ep['plans'][1]['prior'][0][0] = 99
    elif corruption == 'padding': ep['plans'][1]['prior'][31][0] = 99
    elif corruption == 'compile': ep['plans'][1]['compile_graphs_delta'] = 1
    elif corruption == 'prefix': ep['plans'][1]['executed_actions'][0] = [99.] * 7
    else: ep.update(success=False, termination_reason='max_steps')
    with pytest.raises((AssertionError, ValueError)):
        verify_episode(ep, dict(initial_state=[1.], bootstrap_normalized_action=np.ones((32, 7))))


def test_runner_has_no_baseline_replay_or_extra_policy_dispatch():
    import ast
    tree = ast.parse((ROOT / 'experiments/libero/run_n1_refinement.py').read_text())
    calls = [n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    assert 'replay_baseline' not in calls
    assert len(METHODS) == 4 and {s for s, _ in METHOD_SPECS.values()} == {.5, .75}
