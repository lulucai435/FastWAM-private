"""All current Video-V layers; an opt-in return and hard guards forbid Action NFE."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from io_utils import read, save, sha, validate_plan
from feature_defs import PRIMARY, current_features

HERE = Path(__file__).resolve().parent
ASSETS = Path('/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets')


def install_action_guards(model, counts):
    def forbidden(*args, **kwargs):
        counts['forbidden_action_attempts'] += 1
        raise RuntimeError('ZERO-ACTION-NFE CONTRACT: Action-DiT invocation forbidden')
    # Preinstall the compiled attribute: infer_action must not compile action code.
    model._denoise_action_with_video_cache_compiled = forbidden
    model._denoise_action_with_video_cache = forbidden
    model._denoise_action_with_video_cache_and_pooled_features = forbidden
    model.mot.forward_action_with_video_cache = forbidden
    model.mot.forward_action_with_video_cache_tensor = forbidden
    model.mot.forward_action_with_video_cache_tensor_with_pooled_features = forbidden
    model.infer_action_scheduler.build_inference_schedule = forbidden
    model.action_expert.forward = forbidden
    model.action_expert.prepare = forbidden
    handles = []
    for block in model.action_expert.blocks:
        handles.append(block.self_attn.q.register_forward_pre_hook(forbidden))
    handles.append(model.action_expert.register_forward_pre_hook(forbidden))
    return handles


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    plan = validate_plan(args.plan)
    root = Path(plan['output'])
    root.mkdir(exist_ok=False)
    (root / 'states').mkdir()
    entries = read(HERE / 'INPUTS.json')['entries']
    archived = read(HERE / 'STAGE1_INVENTORY.json')['entries']
    assert len(entries) == len(archived) == 772
    torch.set_num_threads(4)
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import torch._inductor.config as compiler
    from torch._dynamo.utils import counters
    import eval_libero_single as evaluator
    from validate_future_prior_probe import CHECKPOINT_SHA256, STATS_SHA256, PRETRAINED_ASSETS
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert not compiler.emulate_precision_casts
    for name, digest in dict(PRETRAINED_ASSETS, **{'libero_uncond_2cam224.pt': CHECKPOINT_SHA256,
            'libero_uncond_2cam224_dataset_stats.json': STATS_SHA256}).items():
        assert sha(ASSETS / name) == digest, name
    cfg = OmegaConf.load(HERE / 'collection_config.yaml')
    cfg.output_dir = str(root)
    cfg.EVALUATION.output_dir = str(root)
    cfg.FUTURE_PRIOR.enabled = False
    OmegaConf.resolve(cfg)
    OmegaConf.save(cfg, root / 'config.yaml', resolve=True)
    evaluator.set_global_seed(42, get_worker_init_fn=False)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda')
    evaluator._load_model_checkpoint(model, str(ASSETS / 'libero_uncond_2cam224.pt'))
    model = model.to('cuda').eval()
    assert model.video_expert.video_attention_mask_mode == 'first_frame_causal'
    assert model.mot.num_layers == 30
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(evaluator.load_dataset_stats_from_json(
        str(ASSETS / 'libero_uncond_2cam224_dataset_stats.json')))
    counts = dict(warmup_prefills=0, measured_prefills=0, action_nfe=0,
                  forbidden_action_attempts=0, environment_steps=0)
    handles = install_action_guards(model, counts)
    noise = torch.randn((1, 48, 2, 14, 28), generator=torch.Generator().manual_seed(71))
    save(root / 'runtime.json', dict(gpu=torch.cuda.get_device_name(0),
        gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
        torch=torch.__version__, cuda=torch.version.cuda, compiled_video_prefill=True,
        action_guards_installed=True, checkpoint_sha256=CHECKPOINT_SHA256,
        plan_sha256=sha(args.plan), harness_dir=str(HERE), dtype='bfloat16',
        first_frame_causal=True, future_noise_seed=71, primary_l19='reused archived tensors'))

    def inputs(entry):
        state = entry['current']
        assert sha(state['file']) == state['sha256']
        with np.load(state['file'], allow_pickle=False) as data:
            images = {name: data['frames_' + name][0].copy() for name in ('image', 'wrist_image')}
            proprio = torch.from_numpy(data['normalized_proprio'].copy())
            latent = torch.from_numpy(data['observation_latent'].copy())
        h, w = map(int, cfg.data.train.video_size)
        image = evaluator._images_to_model_input(images, cfg, processor, w, h, 'cuda', model.torch_dtype)
        return dict(prompt=evaluator.DEFAULT_PROMPT.format(task=state['instruction']),
            input_image=image, proprio=proprio, action_horizon=32, num_inference_steps=10,
            sigma_shift=5, seed=42, rand_device='cpu', tiled=False, compile_action_infer=True,
            future_video_noise=noise, prefill_current_v_only=True), latent

    def prefill(kw):
        before_cpu = torch.get_rng_state().clone()
        before_cuda = torch.cuda.get_rng_state_all()
        result = model.infer_action(**kw)
        assert set(result) == {'current_video_v', 'first_frame_latents', 'tokens_per_frame',
                               'video_seq_len', 'actual_action_nfe'}
        assert result['actual_action_nfe'] == counts['forbidden_action_attempts'] == 0
        assert result['tokens_per_frame'] == 98 and result['video_seq_len'] == 294
        values = result['current_video_v']
        assert values.shape == (30, 98, 3072) and values.dtype == torch.bfloat16
        assert torch.isfinite(values).all()
        assert torch.equal(before_cpu, torch.get_rng_state())
        assert all(torch.equal(a, b) for a, b in zip(before_cuda, torch.cuda.get_rng_state_all()))
        return result

    started = time.monotonic()
    kw, _ = inputs(entries[0])
    for _ in range(3):
        result = prefill(kw)
        counts['warmup_prefills'] += 1
        save(root / 'COUNTS.json', counts)
        del result
    print('PREFILL_ONLY_WARMUP_COMPLETE', counts, flush=True)
    rows, matrices = [], []
    for entry, old in zip(entries, archived):
        assert entry['key'] == old['key']
        assert entry['current']['sha256'] == old['source_plan_sha256']
        assert sha(old['file']) == old['sha256']
        kw, expected_latent = inputs(entry)
        graphs_before = int(counters['stats'].get('unique_graphs', 0))
        result = prefill(kw)
        counts['measured_prefills'] += 1
        save(root / 'COUNTS.json', counts)
        values = result['current_video_v']
        old_values = torch.load(old['file'], map_location='cpu', weights_only=True)['current']
        delta = values[19].float() - old_values.float()
        latent_delta = result['first_frame_latents'].float() - expected_latent.float()
        # Record compile/graph numerical drift without inventing a blocking equality gate.
        diagnostic = dict(l19_equal=torch.equal(values[19], old_values),
            l19_relative_l2=float(delta.norm()/old_values.float().norm().clamp_min(1e-12)),
            latent_max_abs=float(latent_delta.abs().max()))
        primary = values.clone()
        primary[19] = old_values
        matrix = np.stack([current_features(value.float().numpy())[0] for value in primary])
        filename = f"states/state{entry['id']:05d}.pt"
        path = root / filename
        with path.open('xb') as stream:
            torch.save(dict(id=entry['id'], key=entry['key'], current_v=values,
                current_seed=71, layers=list(range(30)), action_nfe=0), stream)
        restored = torch.load(path, map_location='cpu', weights_only=True)
        assert torch.equal(restored['current_v'], values)
        rows.append(dict(id=entry['id'], key=entry['key'], file=filename, sha256=sha(path),
            source_plan_sha256=entry['current']['sha256'], archived_l19_sha256=old['sha256'],
            observed_action_nfe=0, rng_unchanged=True, **diagnostic,
            compile_graphs_delta=int(counters['stats'].get('unique_graphs', 0))-graphs_before))
        matrices.append(matrix)
        save(root / 'PROGRESS.json', dict(states=rows, counts=counts))
        print('CURRENT_V_LAYERS_STATE_COMPLETE', entry['id'], entry['key'], diagnostic, flush=True)
        del result, values, primary, restored
    x = np.stack(matrices).reshape(772, 180)
    names = np.array([f'l{layer:02d}/V/{name}' for layer in range(30) for name in PRIMARY])
    with np.load(HERE / 'STAGE1_FEATURES.npz', allow_pickle=False) as old:
        assert old['keys'].tolist() == [str(e['key']) for e in entries]
        np.testing.assert_allclose(x[:, 19*6:20*6], old['X'][:, :6], rtol=1e-12, atol=1e-12)
        np.savez_compressed(root / 'FEATURES.npz', X=x, names=names,
            **{name: old[name] for name in ('s', 'y', 'tasks', 'keys', 's_bins', 's_bin_edges')})
    assert counts == dict(warmup_prefills=3, measured_prefills=772, action_nfe=0,
                         forbidden_action_attempts=0, environment_steps=0)
    save(root / 'FEATURES_COMPLETE.json', dict(states=rows, counts=counts,
        features_sha256=sha(root / 'FEATURES.npz'), runtime_sha256=sha(root / 'runtime.json'),
        plan_sha256=sha(args.plan), elapsed_seconds=time.monotonic()-started))
    print('ALL_CURRENT_V_LAYERS_COMPLETE', counts, flush=True)


if __name__ == '__main__':
    main()
