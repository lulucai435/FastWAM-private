"""Offline replay of missing initial current KV, with exact overlap merge gates."""
import argparse
from pathlib import Path

import numpy as np
import torch

from common import HERE, PREVIOUS, RAW, module, read, save, sha
from validate_recovery import verify

ASSETS = Path('/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets')


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cat, selection = verify()
    torch.set_num_threads(8)
    import torch._inductor.config as compiler
    from torch._dynamo.utils import counters
    from audit_one_pass_future_kv import trace_calls
    from validate_future_prior_probe import CHECKPOINT_SHA256, STATS_SHA256, PRETRAINED_ASSETS
    old_extract = module('pinned_old_extractor', PREVIOUS / 'frozen_v2/extract.py')
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert 'H100' in torch.cuda.get_device_name(0)
    assert not compiler.emulate_precision_casts
    for name, digest in dict(PRETRAINED_ASSETS, **{'libero_uncond_2cam224.pt': CHECKPOINT_SHA256,
            'libero_uncond_2cam224_dataset_stats.json': STATS_SHA256}).items():
        assert sha(ASSETS / name) == digest, name
    args.output.mkdir(exist_ok=False)
    (args.output / 'kv').mkdir()
    import hydra
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import eval_libero_single as evaluator
    source = Path(cat['production_source'])
    with hydra.initialize_config_dir(config_dir=str(source / 'configs'), version_base=None):
        cfg = hydra.compose(config_name='sim_libero', overrides=[
            'task=libero_uncond_2cam224_1e-4', f'ckpt={ASSETS}/libero_uncond_2cam224.pt',
            f'EVALUATION.dataset_stats_path={ASSETS}/libero_uncond_2cam224_dataset_stats.json',
            f'EVALUATION.output_dir={args.output}', 'seed=42', 'mixed_precision=bf16',
            'EVALUATION.replan_steps=16', 'EVALUATION.num_inference_steps=10',
            'EVALUATION.sigma_shift=5.0', 'EVALUATION.compile_action_infer=true',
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
    noise = torch.randn((1, 48, 2, 14, 28), generator=torch.Generator().manual_seed(71))

    def inputs(state):
        assert sha(state['file']) == state['sha256']
        with np.load(state['file'], allow_pickle=False) as d:
            images = {c: d['frames_' + c][0].copy() for c in ('image', 'wrist_image')}
            proprio = torch.from_numpy(d['normalized_proprio'].copy())
            sampling = {k: torch.from_numpy(d[k].copy()) for k in ('initial_noise', 'initial_flow_state', 'timesteps', 'deltas')}
            latent = torch.from_numpy(d['observation_latent'].copy())
        h, w = map(int, cfg.data.train.video_size)
        image = evaluator._images_to_model_input(images, cfg, processor, w, h, 'cuda', model.torch_dtype)
        return dict(prompt=evaluator.DEFAULT_PROMPT.format(task=state['instruction']), input_image=image,
            proprio=proprio, action_horizon=32, num_inference_steps=10, sigma_shift=5, seed=42,
            rand_device='cpu', tiled=False, compile_action_infer=True, return_sampling_metadata=True,
            return_video_probe_cache=True), sampling, latent

    def original_bundle(entry, identity, kind):
        path = RAW / 'kv' / entry['file']
        assert path.parent == RAW / 'kv' and sha(path) == entry['sha256']
        data = torch.load(path, map_location='cpu', weights_only=True)
        assert data['identity'] == identity == entry['identity']
        assert data['kind'] == kind == entry['kind'] and data['seed'] == entry['seed'] == 71
        assert data['kv'].shape == (30, 2, 98, 3072) and data['kv'].dtype == torch.bfloat16
        return data['kv']

    # Exactly the old warmup state and count; do not warm up on a different cohort.
    kw, _, _ = inputs(cat['states'][0])
    for _ in range(3):
        result = model.infer_action(**kw, future_video_noise=noise)
        del result
    torch.cuda.synchronize()
    print('WARMUP_COMPLETE', flush=True)
    runtime = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                   compiled=True, emulate_precision_casts=False, dtype='bfloat16',
                   checkpoint_sha256=CHECKPOINT_SHA256, stats_sha256=STATS_SHA256,
                   production_source_sha256=cat['production_source_sha256'],
                   manifest_sha256=sha(HERE / 'MANIFEST.json'), input_selection_sha256=sha(HERE / 'RECOVERY_INPUTS.json'),
                   measured_calls=48, action_nfe=480, warmup_calls=3, warmup_action_nfe=30,
                   environment_steps=0, training_steps=0)
    save(args.output / 'runtime.json', runtime)
    inventory = []
    missing_ids = {s['id'] for s in selection['missing']}
    # Run all overlap controls first, before committing the missing-cache exports.
    for state in selection['controls'] + selection['missing']:
        sid = state['id']
        old_path = RAW / f'state{sid:04d}.json'
        old = read(old_path)
        kw, sampling, latent = inputs(state)
        assert old_extract.tensor_sha(kw['input_image']) == old['input_image_sha256']
        assert old_extract.tensor_sha(kw['proprio']) == old['proprio_sha256']
        before = int(counters['stats'].get('unique_graphs', 0))
        rng, cuda_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state_all()
        with trace_calls(model, True) as (trace, prepared):
            result = model.infer_action(**kw, future_video_noise=noise)
        old_extract.verify_trace(trace)
        assert int(counters['stats'].get('unique_graphs', 0)) == before
        assert torch.equal(rng, torch.get_rng_state())
        assert all(torch.equal(a, b) for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all()))
        assert not compiler.emulate_precision_casts
        for field, expected in sampling.items():
            assert torch.equal(result['sampling'][field], expected), field
        assert result['sampling']['actual_nfe'] == 10 and result['sampling']['start_sigma'] == 1
        cache, future = result['video_probe_cache'], result['future_video_cache']
        assert future['sigma'] == 1 and future['timestep'] == 1000 and future['tokens_per_frame'] == 98
        assert [s['native_slot'] for s in future['slots']] == [1, 2]
        assert torch.equal(future['input_noise'].cpu(), noise.to(torch.bfloat16))
        assert torch.equal(cache['first_frame_latents'].float().cpu(), latent)
        assert old_extract.tensor_sha(cache['context']) == old['conditioning_sha256']
        action = result['action'].cpu()
        assert torch.equal(action, torch.tensor(old['replayed_action'], dtype=action.dtype)), 'Replayed action changed'
        current = old_extract.packed(cache)
        future1 = old_extract.packed(future['slots'][0])
        entry = next(x for x in old['future'] if x['seed'] == 71)
        assert torch.equal(future1, original_bundle(entry, state['key'], 'future1')), 'Future1 replay mismatch'
        recovered = None
        if sid in missing_ids:
            assert old['current'] is None
            recovered = old_extract.archive(args.output / 'kv' / f'state{sid:04d}_current.pt',
                                            current, state['key'], 'current', 71)
        else:
            assert torch.equal(current, original_bundle(old['current'], state['key'], 'current')), 'Overlap current mismatch'
        row = dict(id=sid, key=state['key'], source_sha256=state['sha256'], old_record_sha256=sha(old_path),
                   current=recovered, overlap_control=sid not in missing_ids,
                   original_current_exact_equal=True if sid not in missing_ids else None,
                   original_future1_exact_equal=True, original_action_exact_equal=True,
                   original_conditioning_exact_equal=True, original_input_hashes_equal=True,
                   latent_equal_original=True, sampling_equal_original=True, trace=trace,
                   global_rng_unchanged=True, compile_graphs_delta=0,
                   current_tensor_sha256=old_extract.tensor_sha(current))
        path = args.output / f'state{sid:04d}.json'
        save(path, row)
        inventory.append(dict(file=path.name, sha256=sha(path)))
        save(args.output / 'PROGRESS.json', inventory)
        print('RECOVERY_STATE_COMPLETE', sid, state['key'], 'missing' if sid in missing_ids else 'control', flush=True)
        del result, prepared, current, future1, cache, future, kw
    assert len(inventory) == 48
    save(args.output / 'RECOVERY_COMPLETE.json', dict(states=inventory, recovered=36, overlap_controls=12,
         exact_merge_gates_passed=True, runtime_sha256=sha(args.output / 'runtime.json'),
         scientific_review_complete=False))
    print('RECOVERY_COMPLETE: 36 recovered, 12 exact controls', flush=True)


if __name__ == '__main__':
    main()
