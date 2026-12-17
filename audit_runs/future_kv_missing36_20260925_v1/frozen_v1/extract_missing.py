"""Supplement 36 missing current caches; no old-output numerical acceptance gate."""
import argparse
from pathlib import Path

import numpy as np
import torch

from common import HERE, PREVIOUS, RAW, module, read, save, sha
from validate_missing import verify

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
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import eval_libero_single as evaluator
    old_extract = module('pinned_extractor', PREVIOUS / 'frozen_v2/extract.py')
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert 'H100' in torch.cuda.get_device_name(0) and not compiler.emulate_precision_casts
    for name, digest in dict(PRETRAINED_ASSETS, **{'libero_uncond_2cam224.pt': CHECKPOINT_SHA256,
            'libero_uncond_2cam224_dataset_stats.json': STATS_SHA256}).items():
        assert sha(ASSETS / name) == digest, name
    args.output.mkdir(exist_ok=False)
    (args.output / 'kv').mkdir()
    cfg = OmegaConf.load(RAW / 'config.yaml')
    cfg.EVALUATION.output_dir = str(args.output)
    OmegaConf.save(cfg, args.output / 'config.yaml', resolve=True)
    evaluator.set_global_seed(42, get_worker_init_fn=False)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda')
    evaluator._load_model_checkpoint(model, str(ASSETS / 'libero_uncond_2cam224.pt'))
    model = model.to('cuda').eval()
    assert model.video_expert.video_attention_mask_mode == 'first_frame_causal'
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(evaluator.load_dataset_stats_from_json(str(ASSETS / 'libero_uncond_2cam224_dataset_stats.json')))
    noise = torch.randn((1, 48, 2, 14, 28), generator=torch.Generator().manual_seed(71))
    counts = dict(warmup_calls=0, measured_calls=0, completed_action_nfe=0)
    runtime = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
        compiled=True, emulate_precision_casts=False, dtype='bfloat16',
        checkpoint_sha256=CHECKPOINT_SHA256, stats_sha256=STATS_SHA256,
        production_source_sha256=cat['production_source_sha256'],
        manifest_sha256=sha(HERE / 'MANIFEST.json'), input_selection_sha256=sha(HERE / 'MISSING_INPUTS.json'),
        overlap_controls=0, exact_replay_gate=False, environment_steps=0, training_steps=0)
    save(args.output / 'runtime.json', runtime)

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

    kw, _, _ = inputs(selection['missing'][0])
    for _ in range(3):
        result = model.infer_action(**kw, future_video_noise=noise)
        counts['warmup_calls'] += 1
        counts['completed_action_nfe'] += result['sampling']['actual_nfe']
        save(args.output / 'COUNTS.json', counts)
        del result
    torch.cuda.synchronize()
    print('MISSING36_WARMUP_COMPLETE', flush=True)
    inventory = []
    for state in selection['missing']:
        sid = state['id']
        old_path = RAW / f'state{sid:04d}.json'
        old = read(old_path)
        assert old['current'] is None and old['key'] == state['key']
        kw, sampling, latent = inputs(state)
        assert old_extract.tensor_sha(kw['input_image']) == old['input_image_sha256']
        assert old_extract.tensor_sha(kw['proprio']) == old['proprio_sha256']
        before = int(counters['stats'].get('unique_graphs', 0))
        rng, cuda_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state_all()
        with trace_calls(model, True) as (trace, prepared):
            result = model.infer_action(**kw, future_video_noise=noise)
        counts['measured_calls'] += 1
        counts['completed_action_nfe'] += result['sampling']['actual_nfe']
        save(args.output / 'COUNTS.json', counts)
        old_extract.verify_trace(trace)
        assert torch.equal(rng, torch.get_rng_state())
        assert all(torch.equal(a, b) for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all()))
        for field, expected in sampling.items():
            assert torch.equal(result['sampling'][field], expected), field
        assert result['sampling']['actual_nfe'] == 10 and result['sampling']['start_sigma'] == 1
        cache, future = result['video_probe_cache'], result['future_video_cache']
        assert torch.equal(future['input_noise'].cpu(), noise.to(torch.bfloat16))
        assert torch.equal(cache['first_frame_latents'].float().cpu(), latent)
        assert old_extract.tensor_sha(cache['context']) == old['conditioning_sha256']
        current = old_extract.packed(cache)
        entry = old_extract.archive(args.output / 'kv' / f'state{sid:04d}_current.pt', current, state['key'], 'current', 71)
        row = dict(id=sid, key=state['key'], source_sha256=state['sha256'], old_record_sha256=sha(old_path),
            current=entry, overlap_control=False, exact_replay_gate=False,
            original_action_exact_equal=None, original_future1_exact_equal=None,
            original_current_exact_equal=None, original_conditioning_exact_equal=True,
            original_input_hashes_equal=True, latent_equal_original=True, sampling_equal_original=True,
            trace=trace, global_rng_unchanged=True,
            compile_graphs_delta=int(counters['stats'].get('unique_graphs', 0)) - before,
            current_tensor_sha256=old_extract.tensor_sha(current))
        path = args.output / f'state{sid:04d}.json'
        save(path, row)
        inventory.append(dict(file=path.name, sha256=sha(path)))
        save(args.output / 'PROGRESS.json', inventory)
        print('MISSING36_STATE_COMPLETE', len(inventory), sid, state['key'], flush=True)
        del result, prepared, current, cache, future, kw
    assert len(inventory) == 36
    assert counts == dict(warmup_calls=3, measured_calls=36, completed_action_nfe=390)
    save(args.output / 'RECOVERY_COMPLETE.json', dict(states=inventory, recovered=36, overlap_controls=0,
        exact_replay_gate=False, counts=counts, runtime_sha256=sha(args.output / 'runtime.json'),
        provenance='Separate compiled extraction of missing initial states; no overlap equivalence claim'))
    print('MISSING36_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
