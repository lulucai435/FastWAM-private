"""Extract only fixed l19/V on frozen held-out plans; never replace policy labels."""
import argparse
from pathlib import Path

import numpy as np
import torch

from common import HERE, ASSETS, REFERENCE, SEEDS, FEATURE_SHA, module, read, save, sha, replay_config


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--collection-config', type=Path)
    args = parser.parse_args()
    root = args.output / 'features'
    root.mkdir(exist_ok=False)
    cat = read(args.output / 'INPUTS.json')
    torch.set_num_threads(8)
    import torch._inductor.config as compiler
    from torch._dynamo.utils import counters
    from audit_one_pass_future_kv import trace_calls
    from validate_future_prior_probe import CHECKPOINT_SHA256, STATS_SHA256, PRETRAINED_ASSETS
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import eval_libero_single as evaluator
    old = module('pinned_kv_helpers', REFERENCE / 'extract.py')
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert 'H100' in torch.cuda.get_device_name(0) and not compiler.emulate_precision_casts
    for name, expected in dict(PRETRAINED_ASSETS, **{'libero_uncond_2cam224.pt': CHECKPOINT_SHA256,
            'libero_uncond_2cam224_dataset_stats.json': STATS_SHA256}).items():
        assert sha(ASSETS / name) == expected
    cfg = replay_config(args.collection_config or args.output / 'collection/manager_config.yaml', root)
    OmegaConf.save(cfg, root / 'config.yaml', resolve=True)
    evaluator.set_global_seed(42, get_worker_init_fn=False)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda')
    evaluator._load_model_checkpoint(model, str(ASSETS / 'libero_uncond_2cam224.pt'))
    model = model.to('cuda').eval()
    assert model.video_expert.video_attention_mask_mode == 'first_frame_causal'
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(evaluator.load_dataset_stats_from_json(str(ASSETS / 'libero_uncond_2cam224_dataset_stats.json')))
    noise = {s: torch.randn((1, 48, 2, 14, 28), generator=torch.Generator().manual_seed(s)) for s in SEEDS}
    counts = dict(warmup_calls=0, measured_calls=0, completed_action_nfe=0)
    save(root / 'runtime.json', dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
        compiled=True, dtype='bfloat16', emulate_precision_casts=False, checkpoint_sha256=CHECKPOINT_SHA256,
        stats_sha256=STATS_SHA256, production_source_sha256=FEATURE_SHA,
        inputs_sha256=sha(args.output / 'INPUTS.json'), harness_manifest_sha256=sha(HERE / 'MANIFEST.json'),
        fixed_layer=19, fixed_feature='V', seeds=list(SEEDS), environment_steps=0, training_steps=0))

    def inputs(state):
        assert sha(state['file']) == state['sha256']
        with np.load(state['file'], allow_pickle=False) as data:
            images = {c: data['frames_' + c][0].copy() for c in ('image', 'wrist_image')}
            proprio = torch.from_numpy(data['normalized_proprio'].copy())
            sampling = {k: torch.from_numpy(data[k].copy()) for k in ('initial_noise', 'initial_flow_state', 'timesteps', 'deltas')}
            latent = torch.from_numpy(data['observation_latent'].copy())
        h, w = map(int, cfg.data.train.video_size)
        image = evaluator._images_to_model_input(images, cfg, processor, w, h, 'cuda', model.torch_dtype)
        return dict(prompt=evaluator.DEFAULT_PROMPT.format(task=state['instruction']), input_image=image,
            proprio=proprio, action_horizon=32, num_inference_steps=10, sigma_shift=5, seed=42,
            rand_device='cpu', tiled=False, compile_action_infer=True, return_sampling_metadata=True,
            return_video_probe_cache=True), sampling, latent

    kw, _, _ = inputs(cat['states'][0])
    for _ in range(3):
        result = model.infer_action(**kw, future_video_noise=noise[71])
        counts['warmup_calls'] += 1
        counts['completed_action_nfe'] += result['sampling']['actual_nfe']
        save(root / 'COUNTS.json', counts)
        del result
    print('HELDOUT_FEATURE_WARMUP_COMPLETE', flush=True)
    inventory = []
    for state in cat['states']:
        kw, sampling, expected_latent = inputs(state)
        current, futures, calls = None, [], []
        for seed in (SEEDS if state['has_next'] else (71,)):
            rng, cuda_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state_all()
            before = int(counters['stats'].get('unique_graphs', 0))
            with trace_calls(model, True) as (trace, prepared):
                result = model.infer_action(**kw, future_video_noise=noise[seed])
            counts['measured_calls'] += 1
            counts['completed_action_nfe'] += result['sampling']['actual_nfe']
            save(root / 'COUNTS.json', counts)
            old.verify_trace(trace)
            assert torch.equal(rng, torch.get_rng_state())
            assert all(torch.equal(a, b) for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all()))
            for field, expected in sampling.items():
                assert torch.equal(result['sampling'][field], expected), field
            assert result['sampling']['actual_nfe'] == 10 and result['sampling']['start_sigma'] == 1
            cache, future = result['video_probe_cache'], result['future_video_cache']
            assert future['sigma'] == 1 and future['timestep'] == 1000 and future['tokens_per_frame'] == 98
            assert [s['native_slot'] for s in future['slots']] == [1, 2]
            assert torch.equal(future['input_noise'].cpu(), noise[seed].to(torch.bfloat16))
            assert torch.equal(cache['first_frame_latents'].float().cpu(), expected_latent)
            value = cache['video_v'][19][0].detach().cpu().clone()
            assert value.shape == (98, 3072) and value.dtype == torch.bfloat16 and torch.isfinite(value).all()
            if current is None:
                current = value
            if state['has_next']:
                future_value = future['slots'][0]['video_v'][19][0].detach().cpu().clone()
                assert future_value.shape == value.shape and future_value.dtype == value.dtype and torch.isfinite(future_value).all()
                futures.append(future_value)
            calls.append(dict(seed=seed, trace=trace, current_l19_V_equal_seed71=torch.equal(value, current),
                noise_sha256=old.tensor_sha(future['input_noise']), global_rng_unchanged=True,
                sampling_equal_collection=True, latent_equal_collection=True,
                compile_graphs_delta=int(counters['stats'].get('unique_graphs', 0)) - before))
            del result, prepared, cache, future, value
        payload = dict(key=state['key'], current=current,
            future=torch.stack(futures) if futures else torch.empty((0, 98, 3072), dtype=torch.bfloat16),
            future_seeds=list(SEEDS) if futures else [], current_seed=71, layer=19, feature='V')
        path = root / f"state{state['id']:05d}.pt"
        with path.open('xb') as handle:
            torch.save(payload, handle)
        restored = torch.load(path, map_location='cpu', weights_only=True)
        assert torch.equal(restored['current'], current) and torch.equal(restored['future'], payload['future'])
        row = dict(id=state['id'], key=state['key'], file=path.name, sha256=sha(path),
            source_sha256=state['sha256'], calls=calls, input_image_sha256=old.tensor_sha(kw['input_image']),
            proprio_sha256=old.tensor_sha(kw['proprio']))
        inventory.append(row)
        save(root / 'PROGRESS.json', inventory)
        print('HELDOUT_FEATURE_STATE_COMPLETE', state['id'], state['key'], flush=True)
        del kw, current, futures, payload, restored
    expected_calls = sum(4 if s['has_next'] else 1 for s in cat['states'])
    assert counts == dict(warmup_calls=3, measured_calls=expected_calls, completed_action_nfe=10 * (expected_calls + 3))
    save(root / 'FEATURES_COMPLETE.json', dict(states=inventory, counts=counts,
        runtime_sha256=sha(root / 'runtime.json'), inputs_sha256=sha(args.output / 'INPUTS.json')))
    print('HELDOUT_FEATURES_COMPLETE', len(inventory), flush=True)


if __name__ == '__main__':
    main()
