"""Offline GPU entrypoint. Requires a confirmed plan and frozen source manifest.

No submission, environment rollout, training, automatic retry or allocator.
"""
import argparse
import inspect
from pathlib import Path
import sys

import numpy as np
import torch

from artifacts import read, save, sha, verify_manifest, save_state, verify_state
from sweep import run_state_sweep


def validate_plan(path):
    plan = read(path)
    if plan.get('schedule_confirmed') is not True or plan.get('sigma_shift') not in (1., 5.):
        raise ValueError('An explicit user-confirmed schedule is required')
    source = Path(plan['source']).resolve()
    verify_manifest(source, plan['source_manifest_sha256'])
    for name in ('inputs', 'collection_config'):
        if sha(plan[name]) != plan[name + '_sha256']:
            raise ValueError(f'Changed {name}')
    for row in plan['harness_files']:
        if sha(row['path']) != row['sha256']:
            raise ValueError(f'Changed harness file: {row["path"]}')
    # Require complete execution-path coverage, not a manifest containing one arbitrary file.
    root = Path(__file__).resolve().parent
    required = {str(root / name) for name in ('collect_compute.py', 'artifacts.py', 'sweep.py',
                                             'definitions.py', 'analyze_compute.py', 'review_compute.py',
                                             'run_compute.sh')}
    if not required.issubset({str(Path(row['path']).resolve()) for row in plan['harness_files']}):
        raise ValueError('Incomplete harness manifest')
    catalog = read(plan['inputs'])
    if (catalog['states'], catalog['tasks'], catalog['episodes']) != (772, 28, 84):
        raise ValueError('Unexpected cohort size')
    if len(catalog['entries']) != 772 or [e['id'] for e in catalog['entries']] != list(range(772)):
        raise ValueError('Incomplete or reordered cohort')
    return plan, catalog, source


def load_config(path, output):
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(path)
    # A saved Hydra config may contain ${now:...}. This irrelevant training-log
    # destination must be pinned before resolving outside Hydra.
    cfg.output_dir = str(output)
    cfg.EVALUATION.output_dir = str(output)
    cfg.FUTURE_PRIOR.enabled = False
    OmegaConf.resolve(cfg)
    return cfg


def raw_state(entry):
    for which in ('previous', 'current'):
        if sha(entry[which]['file']) != entry[which]['sha256']:
            raise ValueError(f'Changed original {which} plan')
    with np.load(entry['previous']['file'], allow_pickle=False) as data:
        previous = data['normalized_action'].copy()
    with np.load(entry['current']['file'], allow_pickle=False) as data:
        images = {name: data['frames_' + name][0].copy() for name in ('image', 'wrist_image')}
        proprio = torch.from_numpy(data['normalized_proprio'].copy())
        epsilon = data['initial_noise'].copy()
    np.testing.assert_array_equal(previous[16:32], np.asarray(entry['prior_normalized_16x7'], dtype=np.float32))
    if proprio.shape != (1, 8):
        raise ValueError('Expected original normalized eight-dimensional proprioception')
    return images, proprio, previous, epsilon


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    plan, catalog, source = validate_plan(args.plan)
    if args.output.exists():
        raise FileExistsError('Use a unique attempt output; no implicit overwrite or retry')
    # The launcher pins imports before Python starts; verify rather than silently
    # importing a model from the mutable main checkout.
    import torch._inductor.config as compiler
    from torch._dynamo.utils import counters
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import eval_libero_single as evaluator
    from validate_future_prior_probe import CHECKPOINT_SHA256, STATS_SHA256, PRETRAINED_ASSETS
    Path(evaluator.__file__).resolve().relative_to(source)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('This audit requires exactly one visible GPU')
    if 'H100' not in torch.cuda.get_device_name(0) or compiler.emulate_precision_casts:
        raise RuntimeError('Unexpected hardware or precision configuration')
    torch.set_num_threads(8)
    assets = Path(plan['assets'])
    for name, expected in dict(PRETRAINED_ASSETS, **{'libero_uncond_2cam224.pt': CHECKPOINT_SHA256,
            'libero_uncond_2cam224_dataset_stats.json': STATS_SHA256}).items():
        if sha(assets / name) != expected:
            raise ValueError(f'Asset hash mismatch: {name}')
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / 'RUN_PLAN.json', plan)
    save(args.output / 'INPUTS.json', catalog)
    cfg = load_config(plan['collection_config'], args.output)
    OmegaConf.save(cfg, args.output / 'config.yaml', resolve=True)
    evaluator.set_global_seed(42, get_worker_init_fn=False)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda')
    Path(inspect.getfile(type(model))).resolve().relative_to(source)
    evaluator._load_model_checkpoint(model, str(assets / 'libero_uncond_2cam224.pt'))
    model = model.to('cuda').eval()
    if model.video_expert.video_attention_mask_mode != 'first_frame_causal':
        raise ValueError('Expected first_frame_causal')
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(evaluator.load_dataset_stats_from_json(
        str(assets / 'libero_uncond_2cam224_dataset_stats.json')))
    runtime = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
        compiled=True, dtype='bfloat16', emulate_precision_casts=False,
        checkpoint_sha256=CHECKPOINT_SHA256, stats_sha256=STATS_SHA256,
        source_manifest_sha256=plan['source_manifest_sha256'], inputs_sha256=plan['inputs_sha256'],
        plan_sha256=sha(args.output / 'RUN_PLAN.json'), executable=sys.executable,
        environment_steps=0, training_steps=0,
        candidate_video_path='original current-only prefill; existing fixed future-real scores reused',
        expected_measured_nfe=42460, expected_warmup_nfe=30,
        sampling_note='first latent/timestep vary with N; common epsilon and conditioning')
    save(args.output / 'runtime.json', runtime)

    def inputs(entry):
        images, proprio, previous, epsilon = raw_state(entry)
        h, w = map(int, cfg.data.train.video_size)
        image = evaluator._images_to_model_input(images, cfg, processor, w, h, 'cuda', model.torch_dtype)
        conditioning = dict(prompt=evaluator.DEFAULT_PROMPT.format(task=entry['current']['instruction']),
                            input_image=image, proprio=proprio, tiled=False)
        return conditioning, previous, epsilon

    conditioning, _, epsilon = inputs(catalog['entries'][0])
    warmup_nfe = 0
    for index in range(3):
        result = model.infer_action(**conditioning, action_horizon=32, num_inference_steps=10,
            sigma_shift=plan['sigma_shift'], seed=42, rand_device='cpu', compile_action_infer=True,
            initial_noise=torch.from_numpy(epsilon), return_sampling_metadata=True)
        if result['sampling']['actual_nfe'] != 10:
            raise AssertionError('Unexpected warmup NFE')
        warmup_nfe += 10
        save(args.output / 'WARMUP.json', dict(completed_calls=index+1, metadata_nfe=warmup_nfe))
        del result
    print('PRIOR_COMPUTE_WARMUP_COMPLETE', flush=True)
    inventory = []
    for entry in catalog['entries']:
        conditioning, previous, epsilon = inputs(entry)
        before = int(counters['stats'].get('unique_graphs', 0))
        result = run_state_sweep(model, previous_action=previous, epsilon=epsilon,
            conditioning=conditioning, sigma_shift=plan['sigma_shift'], compiled=True)
        row = save_state(args.output, entry, result, plan['inputs_sha256'], plan['source_manifest_sha256'])
        verify_state(args.output, entry, row, plan['inputs_sha256'],
                     plan['source_manifest_sha256'], plan['sigma_shift'])
        row['compile_graphs_delta'] = int(counters['stats'].get('unique_graphs', 0)) - before
        inventory.append(row)
        save(args.output / 'PROGRESS.json', dict(states=inventory, measured_nfe=55*len(inventory),
            warmup_nfe_metadata=warmup_nfe, completed_total_nfe=55*len(inventory)+warmup_nfe))
        print('PRIOR_COMPUTE_STATE_COMPLETE', entry['id'], entry['key'], flush=True)
    if len(inventory) != 772:
        raise AssertionError('Incomplete sweep')
    save(args.output / 'SWEEP_COMPLETE.json', dict(states=inventory, measured_nfe=55*len(inventory),
        warmup_nfe_metadata=warmup_nfe, completed_total_nfe=55*len(inventory)+warmup_nfe,
        inputs_sha256=plan['inputs_sha256'], source_manifest_sha256=plan['source_manifest_sha256'],
        runtime_sha256=sha(args.output / 'runtime.json'), plan_sha256=sha(args.output / 'RUN_PLAN.json')))
    print('PRIOR_COMPUTE_SWEEP_COMPLETE', len(inventory), flush=True)


if __name__ == '__main__':
    main()
