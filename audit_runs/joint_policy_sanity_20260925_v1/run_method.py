"""Run one E16 method in its own process; unchanged frozen evaluator/model."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from runtime import Adapter, Environment
from preflight import SOURCE, ASSETS, SHARED, sha, save, verify


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=('baseline', 'joint'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    verify(cpu_only=False, assets=False)
    import torch._inductor.config as inductor
    assert not inductor.emulate_precision_casts
    import hydra
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import eval_libero_single as evaluator
    from validate_future_prior_probe import CHECKPOINT_SHA256, STATS_SHA256
    args.output.mkdir(exist_ok=False)
    with hydra.initialize_config_dir(config_dir=str(SOURCE / 'configs'), version_base=None):
        cfg = hydra.compose(config_name='sim_libero', overrides=[
            'task=libero_uncond_2cam224_1e-4', f'ckpt={ASSETS}/libero_uncond_2cam224.pt',
            f'EVALUATION.dataset_stats_path={ASSETS}/libero_uncond_2cam224_dataset_stats.json',
            f'EVALUATION.output_dir={args.output}', 'seed=42', 'mixed_precision=bf16',
            'EVALUATION.num_trials=3', 'EVALUATION.replan_steps=16', 'EVALUATION.num_steps_wait=30',
            'EVALUATION.num_inference_steps=10', 'EVALUATION.sigma_shift=5.0',
            'EVALUATION.compile_action_infer=true', 'EVALUATION.binarize_gripper=true',
            'EVALUATION.use_action_ensembler=false', 'EVALUATION.visualize_future_video=false',
            'EVALUATION.rand_device=cpu', 'EVALUATION.text_cfg_scale=1.0', 'EVALUATION.tiled=false',
            'AUDIT.enabled=false', 'ORACLE_DYNAMIC_N.enabled=false',
            'ADAPTIVE_INTEGRATION.enabled=false', 'FUTURE_PRIOR.enabled=false'])
    OmegaConf.save(cfg, args.output / 'config.yaml', resolve=True)
    evaluator.set_global_seed(42, get_worker_init_fn=False)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda')
    evaluator._load_model_checkpoint(model, str(ASSETS / 'libero_uncond_2cam224.pt'))
    model = model.to('cuda').eval()
    assert model.video_expert.video_attention_mask_mode == 'first_frame_causal'
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(evaluator.load_dataset_stats_from_json(str(ASSETS / 'libero_uncond_2cam224_dataset_stats.json')))
    import mujoco, robosuite
    settings = dict(checkpoint_sha256=CHECKPOINT_SHA256, stats_sha256=STATS_SHA256,
        source_sha256=json.loads((SOURCE / 'SOURCE_MANIFEST.json').read_text())['content_sha256'],
        seed=42, action_n=10, action_horizon=32, sigma_shift=5, execution_horizon=16,
        simulator=dict(mujoco=mujoco.__version__, robosuite=robosuite.__version__, resolution=256),
        video_resolution=list(cfg.data.train.video_size), num_steps_wait=30,
        binarize_gripper=True, use_action_ensembler=False, compiled=True, dtype='bfloat16',
        emulate_precision_casts=False)
    save(args.output / 'runtime.json', dict(method=args.method, settings=settings,
        gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
        harness_sha256=sha(here / 'MANIFEST.json'), inputs_sha256=sha(here / 'MATCHED_INPUTS.json')))
    # Frozen observation warmup only. No simulator episode is consumed.
    replay = json.loads((SHARED / 'BASELINE_REPLAY_INPUTS.json').read_text())
    state = next(s for s in replay['states'] if s['key'] == ['libero_10', 0, 0, 0])
    path = SHARED / state['observation_file']
    assert sha(path) == state['observation_sha256']
    with np.load(path, allow_pickle=False) as data:
        images = {k.removeprefix('image_'): data[k].copy() for k in data.files if k.startswith('image_')}
        proprio = torch.from_numpy(data['normalized_proprio'].copy())
    h, w = map(int, cfg.data.train.video_size)
    image = evaluator._images_to_model_input(images, cfg, processor, w, h, 'cuda', model.torch_dtype)
    noise = torch.randn((1, 48, 2, 14, 28), generator=torch.Generator().manual_seed(71))
    for _ in range(3):
        result = model.infer_action(prompt=evaluator.DEFAULT_PROMPT.format(task=state['instruction']),
            input_image=image, proprio=proprio, action_horizon=32, num_inference_steps=10,
            sigma_shift=5, seed=42, rand_device='cpu', tiled=False, compile_action_infer=True,
            future_video_noise=noise if args.method == 'joint' else None)
        del result
    torch.cuda.synchronize()
    print('WARMUP_COMPLETE', args.method, flush=True)
    adapter = Adapter(evaluator, model, args.method)
    adapter.install()
    inventory = []
    try:
        for prior in json.loads((here / 'MATCHED_INPUTS.json').read_text())['episodes']:
            suite, task_id, episode_id = prior['suite'], prior['task'], prior['episode']
            cfg.EVALUATION.task_suite_name, cfg.EVALUATION.task_id = suite, task_id
            task = evaluator.benchmark.get_benchmark_dict()[suite]().get_task(task_id)
            raw_env, description = evaluator.get_libero_env(task, 256, 42)
            assert description == prior['instruction']
            environment = Environment(raw_env)
            adapter.plans, adapter.environment = [], environment
            payload = dict(**prior, method=args.method, settings=settings, complete=False,
                           success=None, plans=adapter.plans)
            path = args.output / f'{suite}_task{task_id:02d}_episode{episode_id:03d}.json'
            print('EPISODE_START', args.method, suite, task_id, episode_id, flush=True)
            started = time.perf_counter()
            try:
                success, _, _, _ = evaluator.run_single_episode(env=environment,
                    initial_state=np.asarray(prior['initial_state']), task_description=description,
                    model=model, processor=processor, cfg=cfg, episode_idx=episode_id,
                    action_horizon=32, input_h=h, input_w=w, model_device='cuda')
                payload.update(complete=True, success=bool(success),
                    termination_reason='success' if success else 'max_steps',
                    control_steps=environment.steps, wall_seconds=time.perf_counter()-started)
            finally:
                save(path, payload)
                raw_env.close()
            inventory.append(dict(file=path.name, sha256=sha(path), success=bool(success)))
            save(args.output / 'PROGRESS.json', inventory)
            print('EPISODE_COMPLETE', args.method, suite, task_id, episode_id, bool(success), len(adapter.plans), flush=True)
    finally:
        adapter.restore()
    assert len(inventory) == 36
    save(args.output / 'COMPLETE.json', dict(episodes=inventory, runtime_sha256=sha(args.output / 'runtime.json')))


if __name__ == '__main__':
    main()
