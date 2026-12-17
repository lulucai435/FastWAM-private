"""Four N1 policies; reuse frozen timing/evaluator helpers, never replay baselines."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
import run_previous_action_refinement as shared
from run_previous_action_refinement import RuntimeAdapter, TracedEnvironment, sha, save
from n1_refinement import METHODS, METHOD_SPECS, N1Policy


class N1RuntimeAdapter(RuntimeAdapter):
    """Keep the tested timing hooks; replace only the episode policy factory."""
    def start_episode(self, method, environment, episode):
        self.measurement_enabled = True
        self.policy = N1Policy(method)
        self.environment, self.episode = environment, episode
        self.plans = []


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
            sigma = 1.0 if kind == 'bootstrap' else METHOD_SPECS[kind][0]
            prior = None if sigma == 1 else torch.zeros(32, 7)
            if kind != 'bootstrap' and METHOD_SPECS[kind][1]:
                prior[:22] = last_bootstrap[10:]
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = model.infer_action(**kwargs, num_inference_steps=10 if kind == 'bootstrap' else 1,
                                        start_sigma=sigma, action_prior=prior)
            torch.cuda.synchronize()
            records.append(dict(kind=kind, repeat=repeat, seconds=time.perf_counter() - start,
                                nfe=result['sampling']['actual_nfe']))
            if kind == 'bootstrap':
                last_bootstrap = result['action'].clone()
    return records



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'assets', 'inputs', 'output', 'shared'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    harness = Path(__file__).resolve().parent
    harness_manifest = json.loads((harness / 'MANIFEST.json').read_text())
    assert hashlib.sha256(json.dumps(harness_manifest['files'], sort_keys=True).encode()).hexdigest() == harness_manifest['sha256']
    assert args.inputs.resolve().parent == harness
    for entry in harness_manifest['files']:
        assert sha(harness / entry['path']) == entry['sha256']
    assert Path(shared.__file__).resolve().parent == args.shared.resolve()
    shared_manifest = json.loads((args.shared / 'MANIFEST.json').read_text())
    assert shared_manifest['sha256'] == 'a04f83947a895cf79e093a5624816e27d8e3151e141c40bcd26be4bff51ffe20'
    assert hashlib.sha256(json.dumps(shared_manifest['files'], sort_keys=True).encode()).hexdigest() == shared_manifest['sha256']
    for item in shared_manifest['files']:
        assert sha(args.shared / item['path']) == item['sha256']
    existing = json.loads(args.inputs.with_name('EXISTING_RESULTS.json').read_text())
    assert existing['baseline']['planner_calls'] == 558
    assert existing['baseline']['successes'] == 35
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
    existing_runtime = json.loads(args.inputs.with_name('EXISTING_RUNTIME.json').read_text())
    assert torch.cuda.get_device_name(0) == existing_runtime['gpu'], 'Different hardware: existing timing denominator is not comparable'
    assert torch.__version__ == existing_runtime['torch'] and torch.version.cuda == existing_runtime['cuda']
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
                   policy_sha256=sha(Path(__file__).with_name('n1_refinement.py')),
                   gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                   model_load_seconds=time.perf_counter() - started, methods=list(METHODS), episodes_per_method=36,
                   timing='CUDA-synchronized wall clock: complete prediction including prior construction; Action range includes its internal loop overhead. Numerical checks/JSON/env excluded. Two extra Action-range synchronization boundaries remain part of total timing.',
                   existing_results_sha256=sha(args.inputs.with_name('EXISTING_RESULTS.json')),
                   shared_harness_sha256=shared_manifest['sha256'],
                   baseline_environment_reruns=0, baseline_offline_replays=0,
                   future_probes=0, future_rgb_decodes=0, per_state_n10_teachers=0)
    adapter = N1RuntimeAdapter(evaluator, model, processor, cfg)
    adapter.install()
    inventory = []
    try:
        save(args.output / 'runtime.json', runtime)
        print('FROZEN_INPUT_WARMUP', flush=True)
        runtime['warmup'] = warmup(model, processor, cfg, evaluator, baseline, args.inputs)
        from torch._dynamo.utils import counters
        runtime['compiled_graphs_after_warmup'] = int(counters['stats'].get('unique_graphs', 0))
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
    assert len(inventory) == 144
    save(args.output / 'COLLECTION_COMPLETE.json', dict(episodes=inventory, methods=list(METHODS),
                                                       runtime_sha256=sha(args.output / 'runtime.json')))


if __name__ == '__main__':
    main()
