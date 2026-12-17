"""Small standalone latency benchmark. Never runs the scientific episode evaluator.

Imports the reviewed immutable C0 source via PYTHONPATH. Historical inputs are
read-only. Only short, fixed-action simulator fragments are replayed.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch


SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
SOURCE_SHA = 'c73d737887edf870752086a491479cb6c477a85afc0a2710eacdeeab79ed12bb'


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def stats(values):
    values = np.asarray(values, dtype=float)
    assert values.size and np.isfinite(values).all() and (values >= 0).all()
    return dict(n=values.size, mean_s=float(values.mean()), median_s=float(np.median(values)),
                p25_s=float(np.percentile(values, 25)), p75_s=float(np.percentile(values, 75)))


def measured(call):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = call()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


@contextmanager
def component_timers(model, samples):
    """Separate diagnostic pass: synchronization overhead is NOT T_plan."""
    targets = [(model, '_encode_input_image_latents_tensor', 'vae_encode'),
               (model, 'encode_prompt', 'text_encoder'),
               (model.video_expert, 'prepare', 'video_prepare'),
               (model, '_prefill_video_cache_compiled', 'video_prefill'),
               (model, '_denoise_action_with_video_cache_compiled', 'action_forward')]
    originals = []
    for owner, name, label in targets:
        original = getattr(owner, name)
        originals.append((owner, name, original))

        def wrapped(*args, _original=original, _label=label, **kwargs):
            result, elapsed = measured(lambda: _original(*args, **kwargs))
            samples.setdefault(_label, []).append(elapsed)
            return result

        setattr(owner, name, wrapped)
    try:
        yield
    finally:
        for owner, name, original in reversed(originals):
            setattr(owner, name, original)


def benchmark_environment(metadata, execution_action, repeats):
    from libero.libero import benchmark
    from libero_utils import get_libero_env, get_libero_dummy_action
    task = benchmark.get_benchmark_dict()[metadata['suite']]().get_task(metadata['task'])
    env, _ = get_libero_env(task, 256, metadata['seed'])
    rows = []
    try:
        # No policy calls. Reset and the 30 settling + first 10 cached actions
        # are outside timing. Then measure cached actions 11..12 and 11..16.
        for repeat in range(repeats + 1):
            env.reset()
            env.set_init_state(np.asarray(metadata['initial_state']))
            for _ in range(30):
                env.step(get_libero_dummy_action())
            for action in execution_action[:10]:
                env.step(action.tolist())
            elapsed, dones = [], []
            for action in execution_action[10:16]:
                start = time.perf_counter()
                _, _, done, _ = env.step(action.tolist())
                elapsed.append(time.perf_counter() - start)
                dones.append(bool(done))
            rows.append(dict(warmup=repeat == 0, step_seconds=elapsed,
                             two_actions_s=sum(elapsed[:2]), six_actions_s=sum(elapsed),
                             done=dones))
    finally:
        env.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 5:
        raise ValueError('At least five steady-state samples required')
    args.output.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one visible CUDA GPU required')
    manifest = json.loads((args.source / 'SOURCE_MANIFEST.json').read_text())
    assert manifest['content_sha256'] == SOURCE_SHA
    for entry in manifest['files']:
        assert digest(args.source / entry['path']) == entry['sha256'], entry['path']
    from validate_future_prior_probe import CHECKPOINT_SHA256, STATS_SHA256, PRETRAINED_ASSETS, LOGGED_ACTION_RMSE_LIMIT
    from hydra import initialize_config_dir, compose
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import eval_libero_single as evaluator
    from future_prior_probe import fixed_probe_noise, probe_native_future_slot
    from future_prior_e12 import decode_prefix, realized_rgb, frozen_frame_features, temporal_distances
    assert Path(evaluator.__file__).resolve().is_relative_to(args.source.resolve())
    checkpoint = args.assets / 'libero_uncond_2cam224.pt'
    stats_path = args.assets / 'libero_uncond_2cam224_dataset_stats.json'
    assert digest(checkpoint) == CHECKPOINT_SHA256
    assert digest(stats_path) == STATS_SHA256
    for relative, expected in PRETRAINED_ASSETS.items():
        assert digest(args.assets / relative) == expected, relative
    with initialize_config_dir(config_dir=str(args.source / 'configs'), version_base=None):
        cfg = compose(config_name='sim_libero', overrides=[
            'task=libero_uncond_2cam224_1e-4', f'ckpt={checkpoint}',
            f'EVALUATION.dataset_stats_path={stats_path}', f'EVALUATION.output_dir={args.output}',
            'EVALUATION.num_inference_steps=10', 'EVALUATION.sigma_shift=5.0',
            'EVALUATION.compile_action_infer=true', 'AUDIT.enabled=false',
            'ORACLE_DYNAMIC_N.enabled=false', 'ADAPTIVE_INTEGRATION.enabled=false',
            'FUTURE_PRIOR.enabled=false'])
    OmegaConf.save(cfg, args.output / 'config.yaml', resolve=True)
    evaluator.set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    report = dict(kind='standalone_timing_not_new_rollout_experiment', source_sha256=SOURCE_SHA,
                  benchmark_sha256=digest(__file__), torch=torch.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(0), gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                  normal_policy=dict(H=32, N=10, start_sigma=1, sigma_shift=5, compile=True),
                  checkpoint_sha256=CHECKPOINT_SHA256, states=[], started_at=time.time(),
                  exclusions=['four-seed audits', 'offline statistics', 'video saving', 'full episodes'],
                  probe_definition='one eager seed-0 future NFE + exact C0 decode/residual helpers; CPU transfers included; not an optimized compiled deployment')

    def save(final=False):
        target = args.output / ('RESULT.json' if final else 'PARTIAL.json')
        target.write_text(json.dumps(report, indent=2) + '\n')

    start = time.perf_counter()
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda')
    evaluator._load_model_checkpoint(model, str(checkpoint))
    model = model.to('cuda').eval()
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(evaluator.load_dataset_stats_from_json(str(stats_path)))
    torch.cuda.synchronize()
    report['model_load_seconds'] = time.perf_counter() - start
    height, width = map(int, cfg.data.train.video_size)
    for suite in SUITES:
        episode_path = args.collection / 'future_prior_e12' / suite / 'task00/episode000/episode.json'
        meta = json.loads(episode_path.read_text())
        plan_record = meta['plans'][0]
        path = episode_path.parent / plan_record['file']
        assert digest(path) == plan_record['sha256']
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key].copy() for key in archive.files}
        assert data['frame_offsets'].tolist() == [0, 4, 8, 12]
        raw_observation = {'agentview_image': data['frames_image'][0, ::-1, ::-1].copy(),
                           'robot0_eye_in_hand_image': data['frames_wrist_image'][0, ::-1, ::-1].copy()}

        def prepare():
            images = evaluator.get_libero_image(raw_observation)
            image = evaluator._images_to_model_input(images, cfg, processor, width, height, 'cuda', model.torch_dtype)
            proprio = evaluator._normalize_proprio(data['raw_proprio'], processor)
            return image, proprio

        def plan(export=False):
            image, proprio = prepare()
            result = model.infer_action(
                prompt=evaluator.DEFAULT_PROMPT.format(task=meta['instruction']), input_image=image,
                proprio=proprio, action_horizon=32, num_inference_steps=10, sigma_shift=5,
                seed=42, rand_device='cpu', tiled=False, text_cfg_scale=1,
                compile_action_infer=True, return_video_probe_cache=export)
            action = evaluator._normalized_action_to_execution(result['action'], processor, binarize_gripper=True)
            return result, action

        row = dict(suite=suite, task=0, episode=0, plan=0, source=str(path),
                   sha256=plan_record['sha256'], warmup_seconds=[], normal_plan_seconds=[],
                   export_plan_seconds=[], component_passes=[], probes=[], environment=[])
        report['states'].append(row)
        print(f'WARMUP {suite}', flush=True)
        for _ in range(3):
            _, elapsed = measured(plan)
            row['warmup_seconds'].append(elapsed)
        reference, _ = plan()
        torch.cuda.synchronize()
        error = reference['action'].numpy() - data['normalized_action']
        row['logged_action_rmse'] = float(np.sqrt(np.mean(error ** 2)))
        assert row['logged_action_rmse'] <= LOGGED_ACTION_RMSE_LIMIT, row['logged_action_rmse']
        for _ in range(args.repeats):
            _, elapsed = measured(plan)
            row['normal_plan_seconds'].append(elapsed)
        # Instrument only after the normal end-to-end samples. Ten synchronized
        # Action calls are summed; remaining integration/copy/Python work is misc.
        for _ in range(5):
            components = {}
            with component_timers(model, components):
                _, total = measured(plan)
            assert len(components['action_forward']) == 10
            assert len(components['video_prefill']) == 1
            row['component_passes'].append(dict(total_s=total, **{k: sum(v) for k, v in components.items()},
                                                misc_s=total - sum(sum(v) for v in components.values())))
        # Opt-in cache ownership copies are measured separately, not silently
        # folded into the normal controller or omitted from deployment overhead.
        for _ in range(2):
            measured(lambda: plan(True))
        cache = None
        for _ in range(5):
            (exported, _), elapsed = measured(lambda: plan(True))
            cache = exported['video_probe_cache']
            assert torch.equal(exported['action'], reference['action'])
            row['export_plan_seconds'].append(elapsed)
        noise = fixed_probe_noise(tuple(cache['first_frame_latents'].shape), 0)
        frames = {camera: data[f'frames_{camera}'] for camera in ('image', 'wrist_image')}
        kwargs = dict(device=model.device, dtype=model.torch_dtype)

        def rgb_probe():
            future = probe_native_future_slot(model, cache, noise)
            predicted = decode_prefix(model.vae, cache['first_frame_latents'], future['prediction'], **kwargs)
            realized = realized_rgb(frames)[1:]
            return temporal_distances(predicted, realized)

        def feature_probe():
            future = probe_native_future_slot(model, cache, noise)
            predicted = decode_prefix(model.vae, cache['first_frame_latents'], future['prediction'], **kwargs)
            realized = realized_rgb(frames)[1:]
            return temporal_distances(frozen_frame_features(model.vae, predicted, **kwargs),
                                      frozen_frame_features(model.vae, realized, **kwargs))

        for _ in range(2):
            measured(feature_probe)
            measured(rgb_probe)
        for _ in range(5):
            _, rgb_total = measured(rgb_probe)
            _, feature_total = measured(feature_probe)
            future, probe_s = measured(lambda: probe_native_future_slot(model, cache, noise))
            pred, decode_s = measured(lambda: decode_prefix(model.vae, cache['first_frame_latents'], future['prediction'], **kwargs))
            real, preprocess_s = measured(lambda: realized_rgb(frames)[1:])
            _, rgb_residual_s = measured(lambda: temporal_distances(pred, real))
            _, feature_residual_s = measured(lambda: temporal_distances(
                frozen_frame_features(model.vae, pred, **kwargs), frozen_frame_features(model.vae, real, **kwargs)))
            row['probes'].append(dict(rgb_total_s=rgb_total, feature_total_s=feature_total,
                                      future_video_s=probe_s, decode_s=decode_s,
                                      realized_preprocess_s=preprocess_s, rgb_residual_s=rgb_residual_s,
                                      feature_residual_with_encodes_s=feature_residual_s))
        print(f'ENVIRONMENT_FRAGMENTS {suite}', flush=True)
        row['environment'] = benchmark_environment(meta, data['execution_action'], repeats=5)
        row['normal_plan_summary'] = stats(row['normal_plan_seconds'])
        save()
        print(json.dumps(dict(suite=suite, plan=row['normal_plan_summary'])), flush=True)
    report['finished_at'] = time.time()
    report['completed'] = True
    save(final=True)


if __name__ == '__main__':
    main()
