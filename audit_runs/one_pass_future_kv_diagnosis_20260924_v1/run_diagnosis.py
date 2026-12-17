"""One frozen state; diagnose, do not modify the production policy."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from diagnostic_core import InstrumentedPrefill, difference, compare_caches, caches_exact, cpu_tree
from audit_one_pass_future_kv import trace_calls
from future_prior_probe import fixed_probe_noise
from validate_future_prior_probe import file_hash, write_json, CHECKPOINT_SHA256, STATS_SHA256, PRETRAINED_ASSETS
from fastwam.models.wan22.wan_video_dit import flash_attention


def kv(result):
    return [result['video_probe_cache']['video_k'], result['video_probe_cache']['video_v']]


@torch.no_grad()
def run_core(fn, inputs):
    torch.compiler.cudagraph_mark_step_begin()
    result = fn(**inputs)
    return cpu_tree(result)


def save_tensor(output, name, value):
    torch.save(cpu_tree(value), output / name)
    return dict(file=name, sha256=file_hash(output / name))


@torch.no_grad()
def diagnose(model, kwargs, historical, output):
    import torch._inductor.config as inductor_config
    report = {'kind': 'single_state_operator_diagnosis', 'rollouts': 0, 'root_cause_proven': False,
              'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
              'gpu_memory_bytes': torch.cuda.get_device_properties(0).total_memory,
              'artifacts': [], 'phases': {},
              'initial_flags': {'emulate_precision_casts': inductor_config.emulate_precision_casts,
                                'force_same_precision': inductor_config.force_same_precision,
                                'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                                'allow_bf16_reduced_precision_reduction': torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                                'flash_sdp': torch.backends.cuda.flash_sdp_enabled(),
                                'memory_efficient_sdp': torch.backends.cuda.mem_efficient_sdp_enabled(),
                                'math_sdp': torch.backends.cuda.math_sdp_enabled()}}

    def checkpoint(phase):
        write_json(output / 'DIAGNOSIS_PARTIAL.json', report)
        print('PHASE_COMPLETE', phase, flush=True)

    variants, prepared = {}, {}
    latent = historical['baseline_current']['first_frame_latents']
    shape = list(latent.shape)
    shape[2] = 2
    noises = {'base': None, 'joint71': fixed_probe_noise(tuple(shape), 71),
              'joint72': fixed_probe_noise(tuple(shape), 72), 'zero': torch.zeros(shape)}
    # Own CPU outputs before the next graph replay, including repeated/reversed order.
    for label, which in [('base', 'base'), ('joint71', 'joint71'), ('joint72', 'joint72'),
                         ('zero', 'zero'), ('joint71_repeat', 'joint71'), ('base_after_joint', 'base')]:
        print('REPRODUCE', label, flush=True)
        with trace_calls(model, True) as (trace, inputs):
            result = model.infer_action(**kwargs, compile_action_infer=True, return_video_probe_cache=True,
                                        return_sampling_metadata=True, future_video_noise=noises[which])
        variants[label] = cpu_tree(result)
        prepared[label] = inputs[0]
        report['artifacts'].append(save_tensor(output, label + '.pt', variants[label]))
    tpf = latent.shape[3] // model.video_expert.patch_size[1] * (latent.shape[4] // model.video_expert.patch_size[2])
    report['phases']['reproduction'] = {
        'baseline_vs_historical': compare_caches(kv(variants['base']),
            [historical['baseline_current']['video_k'], historical['baseline_current']['video_v']], tpf),
        'joint_vs_historical': compare_caches(kv(variants['joint71']),
            [historical['joint_current']['video_k'], historical['joint_current']['video_v']], tpf),
        'baseline_action_vs_historical': difference(variants['base']['action'], historical['baseline_action']),
        'joint_action_vs_historical': difference(variants['joint71']['action'], historical['joint_action']),
        'original_gap': compare_caches(kv(variants['joint71']), kv(variants['base']), tpf),
        'original_action_gap': difference(variants['joint71']['action'], variants['base']['action']),
        'fixed_shape_noise_tests': {name: {'kv': compare_caches(kv(variants[name]), kv(variants['joint71']), tpf),
                                          'action': difference(variants[name]['action'], variants['joint71']['action'])}
                                   for name in ('joint72', 'zero', 'joint71_repeat')},
        'reverse_order_base': compare_caches(kv(variants['base_after_joint']), kv(variants['base']), tpf),
        'reverse_order_base_action': difference(variants['base_after_joint']['action'], variants['base']['action']),
    }
    checkpoint('reproduction')

    # Profile the untouched production graph before adding any instrumentation.
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as prof:
            for name in ('base', 'joint71'):
                with torch.profiler.record_function(name):
                    torch.compiler.cudagraph_mark_step_begin()
                    result = model._prefill_video_cache_compiled(**prepared[name])
                    torch.cuda.synchronize()
                    del result
        prof.export_chrome_trace(str(output / 'production_prefill_trace.json'))
        report['production_kernel_events'] = [dict(name=x.key, count=x.count) for x in prof.key_averages()]
    except RuntimeError as error:
        # A profiler/CUPTI availability problem should not discard numerical probes.
        report['profiler_error'] = str(error)
    checkpoint('production_profile')

    traced = InstrumentedPrefill(model.mot).eval()
    instrumented = torch.compile(traced, mode='reduce-overhead', fullgraph=True)
    captured = {}
    for name in ('base', 'joint71'):
        print('INSTRUMENT', name, flush=True)
        captured[name] = run_core(instrumented, prepared[name])
        report['artifacts'].append(save_tensor(output, 'instrumented_' + name + '.pt', captured[name]))
    stage_rows = {stage: difference(captured['joint71'][2][stage][:, :tpf], value[:, :tpf])
                  for stage, value in captured['base'][2].items()}
    fidelity = {name: compare_caches(captured[name], kv(variants[name]), tpf) for name in captured}
    report['phases']['instrumentation'] = dict(
        fidelity=fidelity, faithful_to_original=all(caches_exact(x) for x in fidelity.values()),
        stage_comparisons=stage_rows,
        earliest_observed_stage=next((name for name, value in stage_rows.items() if not value['exact']), None),
        caution='Returning intermediates can alter fusion; stage evidence is conditional on fidelity checks.')
    checkpoint('instrumentation')

    # Matched-input tests distinguish input-value effects from shape effects.
    block = model.video_expert.blocks[0]
    device = model.device
    records = {}
    for layer in (0, 1):
        prefix = f'{layer:02d}.'
        qa = captured['base'][2][prefix + 'q_rope'].to(device)
        ka = captured['base'][2][prefix + 'k_rope'].to(device)
        va = captured['base'][2][prefix + 'v'].to(device)
        qb = captured['joint71'][2][prefix + 'q_rope'].to(device)
        kb = captured['joint71'][2][prefix + 'k_rope'].to(device)
        vb = captured['joint71'][2][prefix + 'v'].to(device)
        qb[:, :tpf], kb[:, :tpf], vb[:, :tpf] = qa, ka, va
        inputs = [(qa, ka, va, prepared['base']['video_attention_mask']),
                  (qa, kb, vb, prepared['joint71']['video_attention_mask'][:tpf]),
                  (qb, kb, vb, prepared['joint71']['video_attention_mask'])]
        for backend in ('auto', 'math'):
            for compiled in (False, True):
                torch._dynamo.reset()
                context = sdpa_kernel(SDPBackend.MATH) if backend == 'math' else nullcontext()
                def attention(q, k, v, mask):
                    return flash_attention(q, k, v, model.mot.num_heads, mask)
                with context:
                    fn = torch.compile(attention, mode='reduce-overhead', fullgraph=True) if compiled else attention
                    results = []
                    for args in inputs:
                        torch.compiler.cudagraph_mark_step_begin()
                        results.append(fn(*args).detach().cpu().clone())
                key = f'layer{layer}_sdpa_{backend}_compiled{int(compiled)}'
                records[key] = dict(padded_keys=difference(results[1], results[0]),
                                    padded_queries_and_keys=difference(results[2][:, :tpf], results[0]))
                report['artifacts'].append(save_tensor(output, key + '.pt', results))
        del inputs, qa, ka, va, qb, kb, vb
    # Same prefix input, different row count. Extra rows are never consumed.
    operators = [('norm1', block.norm1, 'input'), ('self_o', block.self_attn.o, 'self_attention'),
                 ('cross_q', block.cross_attn.q, 'norm3'), ('cross_o', block.cross_attn.o, 'cross_attention'),
                 ('ffn1', block.ffn[0], 'mlp_input'), ('gelu', block.ffn[1], 'ffn_linear1'),
                 ('ffn2', block.ffn[2], 'ffn_gelu')]
    for name, operator, input_stage in operators:
        a = captured['base'][2]['00.' + input_stage].to(device)
        b = captured['joint71'][2]['00.' + input_stage].to(device)
        b[:, :tpf] = a
        for compiled in (False, True):
            torch._dynamo.reset()
            fn = torch.compile(operator, mode='reduce-overhead', fullgraph=True) if compiled else operator
            torch.compiler.cudagraph_mark_step_begin()
            ra = fn(a).detach().cpu().clone()
            torch.compiler.cudagraph_mark_step_begin()
            rb = fn(b).detach().cpu().clone()
            key = f'{name}_compiled{int(compiled)}'
            records[key] = difference(rb[:, :tpf], ra)
            report['artifacts'].append(save_tensor(output, key + '.pt', [ra, rb]))
    report['phases']['matched_operator_inputs'] = records
    checkpoint('matched_operator_inputs')

    # Diagnostic-only compiler/backend interventions on the ORIGINAL full core.
    # Fresh compilation and no rewriting of the production implementation.
    interventions = {}
    for case in ('fresh_auto', 'emulate_precision_casts', 'math_sdpa'):
        print('INTERVENTION', case, flush=True)
        torch._dynamo.reset()
        import torch._inductor.config as inductor_config
        precision = inductor_config.patch({'emulate_precision_casts': case == 'emulate_precision_casts'})
        backend = sdpa_kernel(SDPBackend.MATH) if case == 'math_sdpa' else nullcontext()
        with precision, backend:
            fn = torch.compile(model.mot.prefill_video_cache_tensor, mode='reduce-overhead', fullgraph=True)
            outputs = {name: run_core(fn, prepared[name]) for name in ('base', 'joint71')}
        interventions[case] = dict(gap=compare_caches(outputs['joint71'], outputs['base'], tpf),
            baseline_vs_original=compare_caches(outputs['base'], kv(variants['base']), tpf),
            joint_vs_original=compare_caches(outputs['joint71'], kv(variants['joint71']), tpf))
        report['artifacts'].append(save_tensor(output, 'intervention_' + case + '.pt', outputs))
        report['phases']['interventions'] = interventions
        checkpoint(case)
    report['execution_complete'] = True
    report['root_cause_proven'] = False  # Human evidence review required, never auto-label a mechanism.
    write_json(output / 'DIAGNOSIS_RESULT.json', report)
    (output / 'RESULTS.md').write_text('# Compiled KV diagnosis\n\nAll diagnostic phases executed.\n'
        'Root-cause attribution awaits review of DIAGNOSIS_RESULT.json, intermediate tensors, and compiler artifacts.\n'
        'No production fix or numerical acceptance change was applied.\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--shared', type=Path, required=True)
    parser.add_argument('--historical', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if (args.output / 'DIAGNOSIS_RESULT.json').exists():
        raise FileExistsError('Never overwrite an existing diagnostic result')
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    for path, digest in [(args.assets / 'libero_uncond_2cam224.pt', CHECKPOINT_SHA256),
                         (args.assets / 'libero_uncond_2cam224_dataset_stats.json', STATS_SHA256),
                         *[(args.assets / p, h) for p, h in PRETRAINED_ASSETS.items()]]:
        assert file_hash(path) == digest, path
    manifest = json.loads((args.historical / 'RUN_RESULT.json').read_text())
    entry = next(s for s in manifest['states'] if s['key'] == ['libero_10', 0, 0, 0])
    previous = next(m for m in entry['modes'] if m['compiled'])
    assert file_hash(args.historical / previous['tensor_file']) == previous['tensor_sha256']
    historical = torch.load(args.historical / previous['tensor_file'], weights_only=True, map_location='cpu')
    import hydra
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from eval_libero_single import (DEFAULT_PROMPT, _images_to_model_input, _load_model_checkpoint,
                                   load_dataset_stats_from_json, set_global_seed)
    with hydra.initialize_config_dir(config_dir=str(args.source / 'configs'), version_base=None):
        cfg = hydra.compose(config_name='sim_libero', overrides=[
            'task=libero_uncond_2cam224_1e-4', f'ckpt={args.assets}/libero_uncond_2cam224.pt',
            f'EVALUATION.dataset_stats_path={args.assets}/libero_uncond_2cam224_dataset_stats.json',
            f'EVALUATION.output_dir={args.output}', 'EVALUATION.sigma_shift=5.0',
            'EVALUATION.num_inference_steps=10', 'EVALUATION.replan_steps=10', 'AUDIT.enabled=false'])
    OmegaConf.save(cfg, args.output / 'config.yaml', resolve=True)
    set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda')
    _load_model_checkpoint(model, str(args.assets / 'libero_uncond_2cam224.pt'))
    model = model.to('cuda').eval()
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(args.assets / 'libero_uncond_2cam224_dataset_stats.json')))
    replay = args.shared / 'BASELINE_REPLAY_INPUTS.json'
    assert file_hash(replay) == '1204963f494864a1b50cacea65d2ce0145de56e3d9a9e1245d6e568d9e433b6b'
    state = next(s for s in json.loads(replay.read_text())['states'] if s['key'] == ['libero_10', 0, 0, 0])
    observation = args.shared / state['observation_file']
    assert file_hash(observation) == state['observation_sha256']
    with np.load(observation, allow_pickle=False) as data:
        images = {k.removeprefix('image_'): data[k].copy() for k in data.files if k.startswith('image_')}
        proprio = torch.from_numpy(data['normalized_proprio'].copy())
    h, w = map(int, cfg.data.train.video_size)
    image = _images_to_model_input(images, cfg, processor, w, h, 'cuda', model.torch_dtype)
    kwargs = dict(prompt=DEFAULT_PROMPT.format(task=state['instruction']), input_image=image,
                  proprio=proprio, action_horizon=32, num_inference_steps=10, sigma_shift=5,
                  seed=42, rand_device='cpu', tiled=False)
    diagnose(model, kwargs, historical, args.output)


if __name__ == '__main__':
    main()
