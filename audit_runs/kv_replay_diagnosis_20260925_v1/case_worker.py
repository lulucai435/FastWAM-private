"""Bounded observational replay diagnosis; numerical differences are results.

No model patch, no merge acceptance, no environment calls. Real input/provenance
violations still abort; full action/KV snapshots are saved before comparisons.
"""
import argparse
from contextlib import nullcontext
import importlib.util
import os
from pathlib import Path
import tarfile

import numpy as np
import torch

from diagnostic_helpers import (ASSETS, HERE, PREVIOUS, RAW, archive, capture_steps,
    compare_kv, cpu, difference, read, save, sequence, sha)
from preflight_diag import verify


def packed(cache):
    return torch.stack([torch.stack([k[0], v[0]]) for k, v in zip(cache['video_k'], cache['video_v'])]).detach().cpu().clone()


def reference_bundle(entry, state, kind):
    path = RAW / 'kv' / entry['file']
    assert path.parent == RAW / 'kv' and sha(path) == entry['sha256']
    data = torch.load(path, map_location='cpu', weights_only=True)
    assert data['identity'] == entry['identity'] == state['key']
    assert data['seed'] == entry['seed'] == 71 and data['kind'] == entry['kind'] == kind
    assert data['kv'].shape == (30, 2, 98, 3072) and data['kv'].dtype == torch.bfloat16
    return data['kv']


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--order', choices=('recovery', 'historical'), required=True)
    parser.add_argument('--replicate', type=int, choices=(0, 1), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    params = verify()
    torch.set_num_threads(8)
    import torch._inductor.config as compiler
    from torch._dynamo.utils import counters
    from audit_one_pass_future_kv import trace_calls
    from validate_future_prior_probe import CHECKPOINT_SHA256, STATS_SHA256, PRETRAINED_ASSETS
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import eval_libero_single as evaluator
    spec = importlib.util.spec_from_file_location('pinned_extractor', PREVIOUS / 'extract.py')
    old_extract = importlib.util.module_from_spec(spec); spec.loader.exec_module(old_extract)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert 'H100' in torch.cuda.get_device_name(0) and not compiler.emulate_precision_casts
    for name, digest in dict(PRETRAINED_ASSETS, **{'libero_uncond_2cam224.pt': CHECKPOINT_SHA256,
             'libero_uncond_2cam224_dataset_stats.json': STATS_SHA256}).items():
        assert sha(ASSETS / name) == digest, name
    args.output.mkdir(exist_ok=False)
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
    noises = {s: torch.randn((1, 48, 2, 14, 28), generator=torch.Generator().manual_seed(s)) for s in (71, 72, 73, 74)}
    counts = dict(warmup_calls=0, measured_joint_calls=0, cached_action_probes=0, completed_action_nfe=0)
    runtime = dict(order=args.order, replicate=args.replicate, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), manifest_sha256=sha(HERE / 'MANIFEST.json'),
        production_source_sha256=params['production_source_sha256'], checkpoint_sha256=CHECKPOINT_SHA256,
        stats_sha256=STATS_SHA256, environment_steps=0, training_steps=0,
        python_hash_seed=os.environ.get('PYTHONHASHSEED'), python_hash_probe=hash('fastwam-replay-diagnosis'),
        flags=dict(emulate_precision_casts=compiler.emulate_precision_casts,
                   force_same_precision=compiler.force_same_precision,
                   matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                   cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                   bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                   deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                   flash_sdp=torch.backends.cuda.flash_sdp_enabled(),
                   efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled(), math_sdp=torch.backends.cuda.math_sdp_enabled()))
    save(args.output / 'runtime.json', runtime)
    report = dict(runtime=runtime, counts=counts, production_calls=[], probes={}, artifacts=[],
                  numerical_mismatches_are_diagnostic_results=True, recovery_merge_authorized=False)

    def checkpoint():
        save(args.output / 'DIAGNOSIS_PARTIAL.json', report)
        save(args.output / 'COUNTS.json', counts)

    def inputs(sid):
        state = params['states'][sid]
        with np.load(state['file'], allow_pickle=False) as data:
            images = {c: data['frames_' + c][0].copy() for c in ('image', 'wrist_image')}
            proprio = torch.from_numpy(data['normalized_proprio'].copy())
            sampling = {k: torch.from_numpy(data[k].copy()) for k in ('initial_noise', 'initial_flow_state', 'timesteps', 'deltas')}
            latent = torch.from_numpy(data['observation_latent'].copy())
        h, w = map(int, cfg.data.train.video_size)
        image = evaluator._images_to_model_input(images, cfg, processor, w, h, 'cuda', model.torch_dtype)
        old = read(RAW / f'state{sid:04d}.json')
        assert old_extract.tensor_sha(image) == old['input_image_sha256']
        assert old_extract.tensor_sha(proprio) == old['proprio_sha256']
        kwargs = dict(prompt=evaluator.DEFAULT_PROMPT.format(task=state['instruction']), input_image=image,
            proprio=proprio, action_horizon=32, num_inference_steps=10, sigma_shift=5, seed=42,
            rand_device='cpu', tiled=False, compile_action_infer=True, return_sampling_metadata=True,
            return_video_probe_cache=True)
        return kwargs, sampling, latent, old

    kwargs, _, _, _ = inputs(0)
    for _ in range(3):
        result = model.infer_action(**kwargs, future_video_noise=noises[71])
        counts['warmup_calls'] += 1
        counts['completed_action_nfe'] += result['sampling']['actual_nfe']
        del result
        checkpoint()
    del kwargs
    torch.cuda.synchronize()
    print('DIAGNOSTIC_WARMUP_COMPLETE', args.order, args.replicate, flush=True)
    old = read(RAW / 'state0001.json')
    ref_action = torch.tensor(old['replayed_action'], dtype=torch.float32)
    ref_current = reference_bundle(old['current'], params['states'][1], 'current')
    ref_future = reference_bundle(next(e for e in old['future'] if e['seed'] == 71), params['states'][1], 'future1')
    first = None
    for label, sid, seed, traced in sequence(args.order):
        kwargs, expected_sampling, expected_latent, old_row = inputs(sid)
        before = int(counters['stats'].get('unique_graphs', 0))
        rng, cuda_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state_all()
        with trace_calls(model, True) as (trace, prepared):
            with (capture_steps(model) if traced else nullcontext([])) as steps:
                result = model.infer_action(**kwargs, future_video_noise=noises[seed])
        counts['measured_joint_calls'] += 1
        counts['completed_action_nfe'] += result['sampling']['actual_nfe']
        cache, future = result['video_probe_cache'], result['future_video_cache']
        snapshot = dict(state_id=sid, key=params['states'][sid]['key'], future_seed=seed,
            action=cpu(result['action']), current=packed(cache), future1=packed(future['slots'][0]),
            context=cpu(cache['context']), context_mask=cpu(cache['context_mask']),
            first_frame_latents=cpu(cache['first_frame_latents']), sampling=cpu(result['sampling']),
            action_steps=steps)
        # Save complete evidence BEFORE interpreting numerical equivalence.
        if sid == 1:
            report['artifacts'].append(archive(args.output / (label + '.pt'), snapshot))
        old_extract.verify_trace(trace)
        assert torch.equal(rng, torch.get_rng_state())
        assert all(torch.equal(a, b) for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all()))
        for field, expected in expected_sampling.items():
            assert torch.equal(snapshot['sampling'][field], expected), field
        assert snapshot['sampling']['actual_nfe'] == 10 and snapshot['sampling']['start_sigma'] == 1
        assert torch.equal(future['input_noise'].cpu(), noises[seed].to(torch.bfloat16))
        assert torch.equal(snapshot['first_frame_latents'].float(), expected_latent)
        assert old_extract.tensor_sha(snapshot['context']) == old_row['conditioning_sha256']
        row = dict(label=label, state_id=sid, future_seed=seed, trace=trace,
            compile_graphs_delta=int(counters['stats'].get('unique_graphs', 0)) - before,
            input_checks_passed=True, action_vs_old=difference(snapshot['action'], torch.tensor(old_row['replayed_action'], dtype=torch.float32)))
        if sid == 1:
            row['current_vs_old'] = compare_kv(snapshot['current'], ref_current)
            row['future1_vs_old'] = compare_kv(snapshot['future1'], ref_future)
            if first is None:
                first = snapshot
            else:
                row['action_vs_first'] = difference(snapshot['action'], first['action'])
                row['current_vs_first'] = compare_kv(snapshot['current'], first['current'])
                row['future1_vs_first'] = compare_kv(snapshot['future1'], first['future1'])
        report['production_calls'].append(row)
        checkpoint()
        print('DIAGNOSTIC_CALL_COMPLETE', label, 'action_exact', row['action_vs_old']['exact'], flush=True)
        del result, prepared, cache, future, snapshot, kwargs

    def action_probe(name, tensor, compiled):
        before = int(counters['stats'].get('unique_graphs', 0))
        kv = tensor.to(device='cuda', dtype=torch.bfloat16)
        context = first['context'].to('cuda')
        context_mask = first['context_mask'].to('cuda')
        mask = model._build_mot_attention_mask(video_seq_len=98, action_seq_len=32,
            video_tokens_per_frame=98, device='cuda')[98:, :]
        latents = first['sampling']['initial_flow_state'].unsqueeze(0).to(device='cuda', dtype=torch.bfloat16)
        times, deltas = model.infer_action_scheduler.build_inference_schedule(num_inference_steps=10,
            device='cuda', dtype=torch.bfloat16, shift_override=5, start_sigma=1)
        assert torch.equal(times.cpu().float(), first['sampling']['timesteps'])
        assert torch.equal(deltas.cpu().float(), first['sampling']['deltas'])
        fn = model._denoise_action_with_video_cache_compiled if compiled else model._denoise_action_with_video_cache
        steps = []
        for timestep, delta in zip(times, deltas):
            if compiled:
                torch.compiler.cudagraph_mark_step_begin()
            step = dict(input=cpu(latents), timestep=cpu(timestep.unsqueeze(0)))
            velocity = fn(latents_action=latents, timestep_action=timestep.unsqueeze(0), context=context,
                context_mask=context_mask, video_cache_k=[kv[i, 0].unsqueeze(0) for i in range(30)],
                video_cache_v=[kv[i, 1].unsqueeze(0) for i in range(30)], action_attention_mask=mask)
            counts['completed_action_nfe'] += 1
            step['velocity'] = cpu(velocity)
            latents = model.infer_action_scheduler.step(velocity, delta, latents)
            steps.append(step)
        action = latents[0].detach().float().cpu().clone()
        artifact = archive(args.output / (name + '.pt'), dict(action=action, steps=steps, compiled=compiled))
        report['artifacts'].append(artifact)
        counts['cached_action_probes'] += 1
        report['probes'][name] = dict(action_vs_old=difference(action, ref_action),
            action_vs_first=difference(action, first['action']),
            compile_graphs_delta=int(counters['stats'].get('unique_graphs', 0)) - before,
            input_kv='new' if name.startswith('new') else 'old', compiled=compiled)
        checkpoint()
        print('ACTION_PROBE_COMPLETE', name, report['probes'][name], flush=True)

    action_probe('new_kv_compiled', first['current'], True)
    action_probe('old_kv_compiled', ref_current, True)
    action_probe('old_kv_eager', ref_current, False)
    cache_root = Path(os.environ['TORCHINDUCTOR_CACHE_DIR'])
    sources = sorted(p for p in cache_root.rglob('*') if p.is_file() and p.suffix in ('.py', '.cpp', '.cu', '.json'))
    code = [dict(path=str(p.relative_to(cache_root)), sha256=sha(p)) for p in sources]
    with tarfile.open(args.output / 'compiler_sources.tar.gz', 'w:gz') as tar:
        for p in sources:
            tar.add(p, arcname=str(p.relative_to(cache_root)), recursive=False)
    save(args.output / 'COMPILER_SOURCES.json', code)
    assert counts == dict(warmup_calls=3, measured_joint_calls=8, cached_action_probes=3, completed_action_nfe=140)
    report['execution_complete'] = True
    report['root_cause_proven'] = False
    report['compiler_sources_sha256'] = sha(args.output / 'compiler_sources.tar.gz')
    save(args.output / 'DIAGNOSIS_COMPLETE.json', report)
    print('DIAGNOSTIC_CASE_COMPLETE', args.order, args.replicate, flush=True)


if __name__ == '__main__':
    main()
