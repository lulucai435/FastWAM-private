"""Three fixed closed-loop policies using the unchanged reviewed LIBERO loop.

Model load and frozen-input compile warm-up precede all evaluated episodes.
No baseline closed-loop rerun, no per-state teacher, no future-video operations.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import torch

from previous_action_refinement import METHODS, PreviousActionPolicy


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


class TracedEnvironment:
    """Delegate simulation unchanged, checking actual executed action prefixes."""
    def __init__(self, environment):
        self.environment = environment
        self.current = None
        self.since_plan = 0
        self.control_steps = 0

    def __getattr__(self, name):
        return getattr(self.environment, name)

    def step(self, action):
        if self.current is not None:
            if self.since_plan >= 10:
                raise ValueError('Skipped scheduled replanning')
            expected = self.current['execution_action'][self.since_plan]
            if not np.array_equal(np.asarray(action), np.asarray(expected)):
                raise ValueError('Environment action differs from generated prefix')
        result = self.environment.step(action)
        if self.current is not None:
            self.current['executed_actions'].append(list(action))
            self.since_plan += 1
            self.control_steps += 1
        return result


class RuntimeAdapter:
    """Temporary policy/timing hooks; evaluator and model source remain unchanged."""
    def __init__(self, evaluator, model, processor, cfg):
        self.evaluator, self.model, self.processor, self.cfg = evaluator, model, processor, cfg
        self.original_infer = model.infer_action
        self.original_predict = evaluator._predict_action_chunk
        if not hasattr(model, '_denoise_action_with_video_cache_compiled'):
            # Same compiler options as the frozen infer_action implementation.
            # Install wrappers BEFORE warm-up, not between warm-up and episodes.
            model._denoise_action_with_video_cache_compiled = torch.compile(
                model._denoise_action_with_video_cache, mode='reduce-overhead', fullgraph=True)
        self.original_denoise = model._denoise_action_with_video_cache_compiled
        self.policy = self.environment = self.episode = None
        self.call_count = 0
        self.measurement_enabled = False

    def install(self):
        @functools.wraps(self.original_infer)
        def infer(*args, **kwargs):
            if not self.measurement_enabled:
                return self.original_infer(*args, **kwargs)
            if args or self.policy.pending is None:
                raise ValueError('Unexpected inference outside a prepared plan')
            self.call_count += 1
            self.last_result = self.original_infer(**dict(kwargs, **self.policy.pending.overrides()))
            return self.last_result

        def denoise(*args, **kwargs):
            if not self.measurement_enabled:
                return self.original_denoise(*args, **kwargs)
            if self.action_calls == 0:
                torch.cuda.synchronize()
                self.action_start = time.perf_counter()
            self.action_calls += 1
            result = self.original_denoise(*args, **kwargs)
            if self.action_calls == self.policy.pending.nfe:
                torch.cuda.synchronize()
                self.action_seconds = time.perf_counter() - self.action_start
            return result

        @functools.wraps(self.original_predict)
        def predict(*args, **kwargs):
            if not self.measurement_enabled:
                raise ValueError('Warm-up must use frozen inputs, not the episode prediction loop')
            from torch._dynamo.utils import counters
            graphs_before = int(counters['stats'].get('unique_graphs', 0))
            torch.cuda.synchronize()
            start = time.perf_counter()
            self.policy.begin_plan(self.environment.since_plan)
            self.action_calls, self.call_count = 0, 0
            self.action_seconds = None
            output = self.original_predict(*args, **kwargs)
            torch.cuda.synchronize()
            planning_seconds = time.perf_counter() - start
            graphs_after = int(counters['stats'].get('unique_graphs', 0))
            if graphs_after != graphs_before:
                raise ValueError('Compilation occurred inside evaluated planning; timing would be contaminated')
            if self.call_count != 1 or self.action_calls != self.policy.pending.nfe:
                raise ValueError('Extra/missing policy inference or Action-DiT evaluations')
            row = self.policy.accept(self.last_result, self.model.infer_action_scheduler,
                                     schedule_dtype=self.model.torch_dtype)
            if row['bootstrap']:
                expected = np.asarray(self.episode['bootstrap_normalized_action'], dtype=np.float32)
                actual = np.asarray(row['normalized_action'], dtype=np.float32)
                error = float(np.sqrt(np.mean((expected - actual) ** 2)))
                row['historical_bootstrap_rmse'] = error
                if error > .001:
                    raise ValueError(f'Bootstrap does not reproduce historical baseline: {error}')
            row.update(planning_seconds=planning_seconds, action_seconds=self.action_seconds,
                       compile_graphs_delta=graphs_after - graphs_before,
                       env_step=30 + self.environment.control_steps,
                       execution_action=np.asarray(output[0], dtype=np.float32).tolist(), executed_actions=[])
            self.plans.append(row)
            self.environment.current = row
            self.environment.since_plan = 0
            return output

        self.model.infer_action = infer
        self.model._denoise_action_with_video_cache_compiled = denoise
        self.evaluator._predict_action_chunk = predict

    def start_episode(self, method, environment, episode):
        self.measurement_enabled = True
        self.policy = PreviousActionPolicy(method)
        self.environment, self.episode = environment, episode
        self.plans = []

    def restore(self):
        self.model.infer_action = self.original_infer
        self.model._denoise_action_with_video_cache_compiled = self.original_denoise
        self.evaluator._predict_action_chunk = self.original_predict


def warmup(model, processor, cfg, evaluator, baseline, inputs):
    """Frozen-input inference only, before ANY episode. Never supplies policy priors."""
    entry = baseline['warmup']
    path = inputs.parent / entry['file']
    assert sha(path) == entry['sha256']
    metadata = next(e for e in baseline['episodes'] if [e['suite'], e['task'], e['episode']] == entry['key'])
    with np.load(path, allow_pickle=False) as data:
        images = {k.removeprefix('image_'): data[k].copy() for k in data.files if k.startswith('image_')}
        proprio = torch.from_numpy(data['normalized_proprio'].copy())
    h, w = map(int, cfg.data.train.video_size)
    image = evaluator._images_to_model_input(images, cfg, processor, w, h, 'cuda', model.torch_dtype)
    kwargs = dict(prompt=evaluator.DEFAULT_PROMPT.format(task=metadata['instruction']), input_image=image,
                  proprio=proprio, action_horizon=32, sigma_shift=5, seed=42, rand_device='cpu',
                  compile_action_infer=True, return_sampling_metadata=True, return_video_probe_cache=False)
    records = []
    last_bootstrap = None
    for kind in ('bootstrap', *METHODS):
        for repeat in range(3):
            sigma = 1.0 if kind in ('bootstrap', 'cold_n2') else .75
            prior = None if sigma == 1 else torch.zeros(32, 7)
            if kind == 'previous_prior_n2':
                prior[:22] = last_bootstrap[10:]
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = model.infer_action(**kwargs, num_inference_steps=10 if kind == 'bootstrap' else 2,
                                        start_sigma=sigma, action_prior=prior)
            torch.cuda.synchronize()
            records.append(dict(kind=kind, repeat=repeat, seconds=time.perf_counter() - start,
                                nfe=result['sampling']['actual_nfe']))
            if kind == 'bootstrap':
                last_bootstrap = result['action'].clone()
    return records


def replay_observation(data):
    """Reconstruct simulator-format fields from saved RGB and axis-angle state.

    The worker checks bitwise float32 state round-trip before timing. No simulator
    is instantiated or advanced; the original prediction preprocessing is reused.
    """
    raw = np.asarray(data['raw_proprio'], dtype=np.float32)
    axis_angle = raw[3:6].astype(np.float64)
    angle = np.linalg.norm(axis_angle)
    xyz = axis_angle * (np.sin(angle / 2) / angle) if angle else np.zeros(3)
    return dict(agentview_image=np.ascontiguousarray(data['image_image'][::-1, ::-1]),
                robot0_eye_in_hand_image=np.ascontiguousarray(data['image_wrist_image'][::-1, ::-1]),
                robot0_eef_pos=raw[:3].copy(), robot0_eef_quat=np.r_[xyz, np.cos(angle / 2)],
                robot0_gripper_qpos=raw[6:].copy())


def replay_baseline(adapter, evaluator, model, processor, cfg, inputs, output):
    """Measure historical inputs only, before creating ANY new policy environment."""
    path = inputs.with_name('BASELINE_REPLAY_INPUTS.json')
    manifest = json.loads(path.read_text())
    assert manifest['baseline_inputs_sha256'] == sha(inputs)
    assert len(manifest['states']) == 558 and manifest['expected_action_nfe'] == 5580
    records = []
    for entry in manifest['states']:
        obs_path = inputs.parent / entry['observation_file']
        assert obs_path.resolve().is_relative_to(inputs.parent.resolve())
        assert sha(obs_path) == entry['observation_sha256']
        with np.load(obs_path, allow_pickle=False) as data:
            obs = replay_observation(data)
            assert np.array_equal(evaluator._extract_sim_state(obs), data['raw_proprio'])
            normalized = evaluator._normalize_proprio(evaluator._extract_sim_state(obs), processor)
            assert np.array_equal(normalized.cpu().numpy(), data['normalized_proprio'])
        # Fresh standalone Full-N10 call at each *recorded old* state. This object
        # has no reset/step methods and cannot execute an environment action.
        adapter.start_episode('cold_n2', SimpleNamespace(since_plan=0, control_steps=entry['env_step'] - 30),
                              dict(bootstrap_normalized_action=entry['expected']['normalized_action']))
        evaluator._predict_action_chunk(obs=obs, task_description=entry['instruction'], model=model,
                                        processor=processor, cfg=cfg, action_horizon=32,
                                        input_w=int(cfg.data.train.video_size[1]),
                                        input_h=int(cfg.data.train.video_size[0]), model_device='cuda')
        row = adapter.plans[0]
        for name in ('initial_noise', 'initial_flow_state', 'timesteps', 'deltas'):
            assert np.array_equal(row[name], entry['expected'][name]), (entry['key'], name)
        assert row['nfe'] == 10 and row['start_sigma'] == 1 and not row['executed_actions']
        records.append(dict(key=entry['key'], observation_sha256=entry['observation_sha256'], plan=row))
        if len(records) % 50 == 0:
            print(f'BASELINE_OFFLINE_REPLAY {len(records)}/558', flush=True)
    result = dict(kind='offline_inference_replay_of_recorded_baseline_inputs',
                  inputs_sha256=sha(path), environment_steps=0, states=records,
                  action_nfe=sum(r['plan']['nfe'] for r in records),
                  total_measured_model_seconds=sum(r['plan']['planning_seconds'] for r in records))
    save(output / 'BASELINE_REPLAY.json', result)
    # Discard all replay policy state before the first newly evaluated episode.
    adapter.policy = adapter.environment = adapter.episode = None
    adapter.plans = []
    adapter.measurement_enabled = False
    return sha(output / 'BASELINE_REPLAY.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'assets', 'inputs', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    harness = Path(__file__).resolve().parent
    harness_manifest = json.loads((harness / 'MANIFEST.json').read_text())
    assert hashlib.sha256(json.dumps(harness_manifest['files'], sort_keys=True).encode()).hexdigest() == harness_manifest['sha256']
    assert args.inputs.resolve().parent == harness
    for entry in harness_manifest['files']:
        assert sha(harness / entry['path']) == entry['sha256']
    source = json.loads((args.source / 'SOURCE_MANIFEST.json').read_text())
    assert source['content_sha256'] == 'c73d737887edf870752086a491479cb6c477a85afc0a2710eacdeeab79ed12bb'
    for item in source['files']:
        assert sha(args.source / item['path']) == item['sha256']
    import eval_libero_single as evaluator
    assert Path(evaluator.__file__).resolve().is_relative_to(args.source.resolve())
    from validate_future_prior_probe import CHECKPOINT_SHA256, STATS_SHA256, PRETRAINED_ASSETS
    from hydra import initialize_config_dir, compose
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    checkpoint = args.assets / 'libero_uncond_2cam224.pt'
    stats = args.assets / 'libero_uncond_2cam224_dataset_stats.json'
    assert sha(checkpoint) == CHECKPOINT_SHA256 and sha(stats) == STATS_SHA256
    for name, digest in PRETRAINED_ASSETS.items():
        assert sha(args.assets / name) == digest
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    baseline = json.loads(args.inputs.read_text())
    expected = {(s, t, e) for s in ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
                for t in range(3) for e in range(3)}
    assert len(baseline['episodes']) == 36
    assert {(e['suite'], e['task'], e['episode']) for e in baseline['episodes']} == expected
    with initialize_config_dir(config_dir=str(args.source / 'configs'), version_base=None):
        cfg = compose(config_name='sim_libero', overrides=[
            'task=libero_uncond_2cam224_1e-4', f'ckpt={checkpoint}',
            f'EVALUATION.dataset_stats_path={stats}', f'EVALUATION.output_dir={args.output}',
            'EVALUATION.num_trials=3', 'EVALUATION.replan_steps=10', 'EVALUATION.num_inference_steps=10',
            'EVALUATION.sigma_shift=5.0', 'EVALUATION.compile_action_infer=true',
            'EVALUATION.visualize_future_video=false', 'EVALUATION.use_action_ensembler=false',
            'AUDIT.enabled=false', 'ORACLE_DYNAMIC_N.enabled=false',
            'ADAPTIVE_INTEGRATION.enabled=false', 'FUTURE_PRIOR.enabled=false'])
    assert cfg.seed == 42 and cfg.EVALUATION.num_steps_wait == 30 and cfg.EVALUATION.binarize_gripper
    OmegaConf.save(cfg, args.output / 'config.yaml', resolve=True)
    evaluator.set_global_seed(42, get_worker_init_fn=False)
    started = time.perf_counter()
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda')
    evaluator._load_model_checkpoint(model, str(checkpoint))
    model = model.to('cuda').eval()
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(evaluator.load_dataset_stats_from_json(str(stats)))
    torch.cuda.synchronize()
    runtime = dict(source_sha256=source['content_sha256'], inputs_sha256=sha(args.inputs),
                   harness_sha256=harness_manifest['sha256'],
                   runner_sha256=sha(Path(__file__)),
                   policy_sha256=sha(Path(__file__).with_name('previous_action_refinement.py')),
                   gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                   model_load_seconds=time.perf_counter() - started, methods=list(METHODS), episodes_per_method=36,
                   timing='CUDA-synchronized wall clock: complete prediction including prior construction; Action range includes its internal loop overhead. Numerical checks/JSON/env excluded. Two extra Action-range synchronization boundaries remain part of total timing.',
                   future_probes=0, future_rgb_decodes=0, per_state_n10_teachers=0)
    adapter = RuntimeAdapter(evaluator, model, processor, cfg)
    adapter.install()
    inventory = []
    try:
        save(args.output / 'runtime.json', runtime)
        print('FROZEN_INPUT_WARMUP', flush=True)
        runtime['warmup'] = warmup(model, processor, cfg, evaluator, baseline, args.inputs)
        from torch._dynamo.utils import counters
        runtime['compiled_graphs_after_warmup'] = int(counters['stats'].get('unique_graphs', 0))
        save(args.output / 'runtime.json', runtime)
        print('BASELINE_OFFLINE_REPLAY_START: 558 old inputs; no environment', flush=True)
        runtime['baseline_replay_sha256'] = replay_baseline(
            adapter, evaluator, model, processor, cfg, args.inputs, args.output)
        save(args.output / 'runtime.json', runtime)
        for method in METHODS:
            for suite in ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10'):
                cfg.EVALUATION.task_suite_name = suite
                for task_id in range(3):
                    cfg.EVALUATION.task_id = task_id
                    task = evaluator.benchmark.get_benchmark_dict()[suite]().get_task(task_id)
                    raw_env, description = evaluator.get_libero_env(task, 256, 42)
                    try:
                        for episode_id in range(3):
                            prior = next(e for e in baseline['episodes'] if
                                         (e['suite'], e['task'], e['episode']) == (suite, task_id, episode_id))
                            assert description == prior['instruction']
                            environment = TracedEnvironment(raw_env)
                            adapter.start_episode(method, environment, prior)
                            path = args.output / method / suite / f'task{task_id:02d}/episode{episode_id:03d}.json'
                            payload = dict(method=method, suite=suite, task=task_id, episode=episode_id,
                                           initial_state=prior['initial_state'], complete=False, success=None,
                                           plans=adapter.plans, source_sha256=source['content_sha256'])
                            print(f'EPISODE_START {method} {suite} {task_id} {episode_id}', flush=True)
                            start = time.perf_counter()
                            try:
                                success, _, _, _ = evaluator.run_single_episode(
                                    env=environment, initial_state=np.asarray(prior['initial_state']),
                                    task_description=description, model=model, processor=processor, cfg=cfg,
                                    episode_idx=episode_id, action_horizon=32,
                                    input_h=int(cfg.data.train.video_size[0]), input_w=int(cfg.data.train.video_size[1]),
                                    model_device='cuda')
                                payload.update(complete=True, success=bool(success),
                                               termination_reason='success' if success else 'max_steps',
                                               control_steps=environment.control_steps,
                                               episode_wall_seconds=time.perf_counter() - start)
                            finally:
                                save(path, payload)
                            summary = dict(method=method, suite=suite, task=task_id, episode=episode_id,
                                           success=bool(success), plans=len(adapter.plans),
                                           action_nfe=sum(p['nfe'] for p in adapter.plans),
                                           model_seconds=sum(p['planning_seconds'] for p in adapter.plans),
                                           file=str(path.relative_to(args.output)), sha256=sha(path))
                            inventory.append(summary)
                            save(args.output / 'PROGRESS.json', dict(episodes=inventory))
                            print(json.dumps(summary), flush=True)
                    finally:
                        raw_env.close()
    finally:
        adapter.restore()
    assert len(inventory) == 108
    save(args.output / 'COLLECTION_COMPLETE.json', dict(episodes=inventory, methods=list(METHODS),
                                                       runtime_sha256=sha(args.output / 'runtime.json')))


if __name__ == '__main__':
    main()
