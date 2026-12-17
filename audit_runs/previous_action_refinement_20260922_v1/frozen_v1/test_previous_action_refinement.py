from pathlib import Path
import sys
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments/libero')]
from previous_action_refinement import METHODS, PreviousActionPolicy
from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from test_future_prior_probe import tiny_model


def fake_result(plan, value=1, dtype=torch.float32):
    noise = torch.randn((1, 32, 7), generator=torch.Generator().manual_seed(42))[0]
    flow = noise if plan.prior is None else .25 * plan.prior + .75 * noise
    scheduler = WanContinuousFlowMatchScheduler()
    t, d = scheduler.build_inference_schedule(plan.nfe, torch.device('cpu'), dtype, start_sigma=plan.start_sigma)
    return {'action': torch.full((32, 7), float(value)), 'sampling': dict(
        initial_noise=noise, initial_flow_state=flow, requested_nfe=plan.nfe,
        actual_nfe=plan.nfe, start_sigma=plan.start_sigma, timesteps=t.float(), deltas=d.float())}


@pytest.mark.parametrize('method', METHODS)
def test_single_bootstrap_then_fixed_n2(method):
    policy = PreviousActionPolicy(method)
    scheduler = WanContinuousFlowMatchScheduler()
    for index in range(4):
        plan = policy.begin_plan(0 if index == 0 else 10)
        assert plan.nfe == (10 if index == 0 else 2)
        assert plan.start_sigma == (1 if index == 0 or method == 'cold_n2' else .75)
        row = policy.accept(fake_result(plan, index + 1), scheduler, schedule_dtype=torch.float32)
        assert row['bootstrap'] == (index == 0)
    policy.reset()
    assert policy.begin_plan(0).nfe == 10


def test_tail_exact_alignment_zero_padding_and_own_output_lifetime():
    policy = PreviousActionPolicy('previous_prior_n2')
    scheduler = WanContinuousFlowMatchScheduler()
    first = fake_result(policy.begin_plan(0))
    first['action'] = torch.arange(224).reshape(32, 7).float()
    policy.accept(first, scheduler, schedule_dtype=torch.float32)
    expected = first['action'][10:].clone()
    first['action'].fill_(-999)
    second = policy.begin_plan(10)
    assert torch.equal(second.prior[:22], expected)
    assert torch.equal(second.prior[22:], torch.zeros(10, 7))
    result = fake_result(second, 17)
    policy.accept(result, scheduler, schedule_dtype=torch.float32)
    third = policy.begin_plan(10)
    assert torch.equal(third.prior[:22], torch.full((22, 7), 17.))
    assert torch.count_nonzero(third.prior[22:]).item() == 0


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('method', METHODS)
def test_proper_n2_schedule_not_n10_prefix_and_bf16_unchanged(method, dtype):
    policy, scheduler = PreviousActionPolicy(method), WanContinuousFlowMatchScheduler()
    policy.accept(fake_result(policy.begin_plan(0), dtype=dtype), scheduler, schedule_dtype=dtype)
    plan = policy.begin_plan(10)
    sample = fake_result(plan, dtype=dtype)
    result = policy.accept(sample, scheduler, schedule_dtype=dtype)
    assert result['ideal_sigma_nodes'][0] == plan.start_sigma
    assert result['ideal_sigma_nodes'][-1] == 0
    assert result['ideal_sigma_nodes'][1] == pytest.approx(5 / 6 if method == 'cold_n2' else 15 / 28)
    prefix, _ = scheduler.build_inference_schedule(10, torch.device('cpu'), dtype, start_sigma=plan.start_sigma)
    assert not torch.equal(sample['sampling']['timesteps'], prefix[:2].float())


@pytest.mark.parametrize('method', METHODS)
def test_actual_tiny_model_no_teacher_no_probe_same_rng(tiny_model, method):
    model, kwargs, vae_calls = tiny_model
    policy = PreviousActionPolicy(method)
    before = torch.get_rng_state().clone()
    calls = []
    handle = model.action_expert.blocks[0].self_attn.q.register_forward_hook(lambda *args: calls.append(1))
    try:
        for index in range(3):
            plan = policy.begin_plan(0 if index == 0 else 10)
            result = model.infer_action(**dict(kwargs, **plan.overrides()))
            assert 'video_probe_cache' not in result and 'video' not in result
            policy.accept(result, model.infer_action_scheduler, schedule_dtype=model.torch_dtype)
    finally:
        handle.remove()
    assert len(calls) == 14  # 10 bootstrap + 2 + 2, not 10 per state
    assert len(vae_calls) == 3  # one ordinary observation encode per plan
    assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.parametrize('invalid', [0, 9, 11, 20])
def test_no_skip_or_misaligned_replanning(invalid):
    p, s = PreviousActionPolicy('previous_prior_n2'), WanContinuousFlowMatchScheduler()
    p.accept(fake_result(p.begin_plan(0)), s, schedule_dtype=torch.float32)
    with pytest.raises(ValueError, match='exactly ten'):
        p.begin_plan(invalid)


@pytest.mark.parametrize('corruption', ['nfe', 'noise', 'flow', 'schedule'])
def test_reject_contract_changes(corruption):
    p, s = PreviousActionPolicy('zero_prior_n2'), WanContinuousFlowMatchScheduler()
    p.accept(fake_result(p.begin_plan(0)), s, schedule_dtype=torch.float32)
    result = fake_result(p.begin_plan(10))
    key = {'nfe': 'actual_nfe', 'noise': 'initial_noise', 'flow': 'initial_flow_state', 'schedule': 'timesteps'}[corruption]
    result['sampling'][key] += 1
    with pytest.raises(ValueError):
        p.accept(result, s, schedule_dtype=torch.float32)


@pytest.mark.parametrize('method', METHODS)
def test_runtime_adapter_one_call_per_plan_actual_prefix_and_episode_reset(monkeypatch, method):
    from types import SimpleNamespace
    import numpy as np
    from run_previous_action_refinement import RuntimeAdapter, TracedEnvironment
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)

    class Model:
        torch_dtype = torch.float32
        infer_action_scheduler = WanContinuousFlowMatchScheduler()
        def __init__(self):
            self.calls = []
            self._denoise_action_with_video_cache_compiled = lambda **kwargs: None
        def infer_action(self, **kwargs):
            self.calls.append(kwargs)
            for _ in range(kwargs['num_inference_steps']):
                self._denoise_action_with_video_cache_compiled()
            plan = SimpleNamespace(nfe=kwargs['num_inference_steps'], prior=kwargs['action_prior'],
                                   start_sigma=kwargs['start_sigma'])
            return fake_result(plan, value=len(self.calls))

    class Env:
        def step(self, action):
            return {}, 0, False, {}

    model = Model()
    def original_predict(**kwargs):
        pred = model.infer_action(seed=42, num_inference_steps=10)
        return pred['action'].numpy(), {}, None, None
    evaluator = SimpleNamespace(_predict_action_chunk=original_predict)
    adapter = RuntimeAdapter(evaluator, model, None, None)
    adapter.install()
    try:
        env = TracedEnvironment(Env())
        adapter.start_episode(method, env, {'bootstrap_normalized_action': np.ones((32, 7))})
        for _ in range(3):
            action, *_ = evaluator._predict_action_chunk()
            for row in action[:10]:
                env.step(row.tolist())
        assert [r['nfe'] for r in adapter.plans] == [10, 2, 2]
        assert sum(r['nfe'] for r in adapter.plans) == 14
        assert len(model.calls) == 3
        assert [r['env_step'] for r in adapter.plans] == [30, 40, 50]
        assert all(len(r['executed_actions']) == 10 for r in adapter.plans)
        assert all(0 <= r['action_seconds'] <= r['planning_seconds'] for r in adapter.plans)
        assert not any(k['return_video_probe_cache'] for k in model.calls)
        if method == 'previous_prior_n2':
            assert torch.equal(model.calls[2]['action_prior'][:22], torch.full((22, 7), 2.))
        adapter.start_episode(method, TracedEnvironment(Env()),
                              {'bootstrap_normalized_action': np.full((32, 7), 4.)})
        evaluator._predict_action_chunk()
        assert model.calls[-1]['num_inference_steps'] == 10
    finally:
        adapter.restore()
    assert evaluator._predict_action_chunk is original_predict


def test_environment_trace_rejects_action_substitution_and_skipped_replan():
    from run_previous_action_refinement import TracedEnvironment
    from types import SimpleNamespace
    env = TracedEnvironment(SimpleNamespace(step=lambda action: ({}, 0, False, {})))
    env.current = dict(execution_action=[[1.] * 7 for _ in range(32)], executed_actions=[])
    with pytest.raises(ValueError, match='differs'):
        env.step([0.] * 7)
    for _ in range(10):
        env.step([1.] * 7)
    with pytest.raises(ValueError, match='Skipped'):
        env.step([1.] * 7)


def synthetic_episode(method, suite, task, episode):
    p, s = PreviousActionPolicy(method), WanContinuousFlowMatchScheduler()
    rows = []
    for index in range(2):
        row = p.accept(fake_result(p.begin_plan(0 if index == 0 else 10), index + 1),
                       s, schedule_dtype=torch.float32)
        row.update(env_step=30 + index * 10, planning_seconds=.1 if index == 0 else .04,
                   compile_graphs_delta=0,
                   action_seconds=.02, historical_bootstrap_rmse=0.,
                   execution_action=[[0.] * 7] * 32, executed_actions=[[0.] * 7] * 10)
        rows.append(row)
    return dict(method=method, suite=suite, task=task, episode=episode, initial_state=[1.],
                complete=True, success=True, termination_reason='success', control_steps=20,
                plans=rows, source_sha256='synthetic_fixture')


def test_analyzer_uses_full_episode_unit_and_includes_bootstrap(tmp_path):
    import hashlib
    import json
    import numpy as np
    from analyze_previous_action_refinement import analyze
    def write(path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload))
        return hashlib.sha256(path.read_bytes()).hexdigest()
    baseline = [dict(suite=s, task=t, episode=e, initial_state=[1.],
                     bootstrap_normalized_action=np.ones((32, 7)).tolist())
                for s in ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
                for t in range(3) for e in range(3)]
    inputs = tmp_path / 'inputs.json'
    for index, b in enumerate(baseline):
        b['baseline_plans'] = 15 + (index >= 18)
    inputs_sha = write(inputs, dict(episodes=baseline))
    replay_rows, replay_inputs = [], []
    for b in baseline:
        for index in range(b['baseline_plans']):
            import copy
            p = copy.deepcopy(synthetic_episode('cold_n2', b['suite'], b['task'], b['episode'])['plans'][0])
            p.update(env_step=30 + index * 10, executed_actions=[])
            key = [b['suite'], b['task'], b['episode'], index]
            replay_rows.append(dict(key=key, observation_sha256='fixture', plan=p))
            replay_inputs.append(dict(key=key, observation_sha256='fixture', env_step=p['env_step'], expected=p))
    manifest_sha = write(inputs.with_name('BASELINE_REPLAY_INPUTS.json'),
                         dict(states=replay_inputs, baseline_inputs_sha256=inputs_sha,
                              environment_steps=0, expected_action_nfe=5580))
    replay_sha = write(tmp_path / 'BASELINE_REPLAY.json',
                       dict(kind='offline_inference_replay_of_recorded_baseline_inputs',
                            states=replay_rows, inputs_sha256=manifest_sha, environment_steps=0,
                            action_nfe=5580, total_measured_model_seconds=55.8))
    runtime_sha = write(tmp_path / 'runtime.json', dict(inputs_sha256=inputs_sha, methods=list(METHODS),
                        baseline_replay_sha256=replay_sha,
                        episodes_per_method=36, future_probes=0, future_rgb_decodes=0,
                        per_state_n10_teachers=0, source_sha256='synthetic_fixture'))
    records = []
    for method in METHODS:
        for b in baseline:
            p = synthetic_episode(method, b['suite'], b['task'], b['episode'])
            file = f"{method}/{b['suite']}/{b['task']}/{b['episode']}.json"
            digest = write(tmp_path / file, p)
            records.append(dict(file=file, sha256=digest, success=True, action_nfe=12))
    write(tmp_path / 'COLLECTION_COMPLETE.json', dict(episodes=records, methods=list(METHODS), runtime_sha256=runtime_sha))
    report = analyze(tmp_path, inputs)
    for m in report['methods'].values():
        assert m['successes'] == m['episodes'] == m['bootstrap_calls'] == 36
        assert m['planner_calls'] == 72 and m['action_nfe'] == 432
        assert m['total_measured_model_seconds'] == pytest.approx(5.04)
        assert m['bootstrap_model_seconds'] == pytest.approx(3.6)
        assert m['steady_planning']['mean_s'] == pytest.approx(.04)
        assert m['total_inference_speedup'] == pytest.approx(55.8 / 5.04)
        assert m['total_inference_time_reduction'] == pytest.approx(1 - 5.04 / 55.8)
        assert len(m['per_task']) == 12 and len(m['per_suite']) == 4
    assert report['paired_prior_attribution']['both_success'] == 36
    # Refuse a duplicated old state, even if an attacker refreshes output hashes.
    replay_rows[-1]['key'] = replay_rows[0]['key']
    changed = __import__('json').loads((tmp_path / 'BASELINE_REPLAY.json').read_text())
    changed['states'] = replay_rows
    runtime_path = tmp_path / 'runtime.json'
    runtime = __import__('json').loads(runtime_path.read_text())
    runtime['baseline_replay_sha256'] = write(tmp_path / 'BASELINE_REPLAY.json', changed)
    marker_path = tmp_path / 'COLLECTION_COMPLETE.json'
    marker = __import__('json').loads(marker_path.read_text())
    marker['runtime_sha256'] = write(runtime_path, runtime)
    write(marker_path, marker)
    with pytest.raises(AssertionError):
        analyze(tmp_path, inputs)


def test_saved_observation_round_trip():
    import math
    import numpy as np
    from run_previous_action_refinement import replay_observation
    for axis in (np.zeros(3), np.array([.1, -.3, 2.8])):
        raw = np.r_[[1, 2, 3], axis, [.02, -.02]].astype(np.float32)
        data = dict(raw_proprio=raw, image_image=np.arange(36, dtype=np.uint8).reshape(3, 4, 3),
                    image_wrist_image=np.ones((3, 4, 3), dtype=np.uint8))
        obs = replay_observation(data)
        q = obs['robot0_eef_quat']
        den = np.sqrt(1 - q[3] * q[3])
        restored = np.zeros(3) if math.isclose(den, 0.) else q[:3] * 2 * math.acos(q[3]) / den
        assert np.array_equal(restored.astype(np.float32), raw[3:6])
        assert np.array_equal(obs['agentview_image'][::-1, ::-1], data['image_image'])


@pytest.mark.parametrize('corruption', ['prior_tail', 'zero_padding', 'executed_prefix', 'early_failure'])
def test_offline_recheck_rejects_invalid_episode(corruption):
    import numpy as np
    from analyze_previous_action_refinement import verify_episode
    episode = synthetic_episode('previous_prior_n2', 'libero_spatial', 0, 0)
    baseline = dict(initial_state=[1.], bootstrap_normalized_action=np.ones((32, 7)))
    if corruption == 'prior_tail':
        episode['plans'][1]['prior'][0][0] = 99
    elif corruption == 'zero_padding':
        episode['plans'][1]['prior'][31][0] = 99
    elif corruption == 'executed_prefix':
        episode['plans'][1]['executed_actions'] = [[99.] * 7] * 10
    else:
        episode.update(success=False, termination_reason='max_steps')
    with pytest.raises((AssertionError, ValueError)):
        verify_episode(episode, baseline)


def test_installed_wrappers_allow_only_frozen_warmup_before_episode(monkeypatch):
    from types import SimpleNamespace
    from run_previous_action_refinement import RuntimeAdapter
    calls = []
    model = SimpleNamespace(infer_action=lambda **kwargs: calls.append(kwargs) or {'action': 'warmup'},
                            _denoise_action_with_video_cache_compiled=lambda **kwargs: 'kernel')
    original_predict = lambda **kwargs: None
    evaluator = SimpleNamespace(_predict_action_chunk=original_predict)
    adapter = RuntimeAdapter(evaluator, model, None, None)
    adapter.install()
    try:
        assert model.infer_action(num_inference_steps=10, seed=42)['action'] == 'warmup'
        assert model._denoise_action_with_video_cache_compiled() == 'kernel'
        assert adapter.policy is None and not adapter.measurement_enabled
        assert calls == [dict(num_inference_steps=10, seed=42)]
        with pytest.raises(ValueError, match='frozen inputs'):
            evaluator._predict_action_chunk()
    finally:
        adapter.restore()


def test_analyzer_rejects_compilation_inside_measured_plan():
    import numpy as np
    from analyze_previous_action_refinement import verify_episode
    payload = synthetic_episode('cold_n2', 'libero_spatial', 0, 0)
    payload['plans'][1]['compile_graphs_delta'] = 1
    with pytest.raises(AssertionError):
        verify_episode(payload, dict(initial_state=[1.], bootstrap_normalized_action=np.ones((32, 7))))
