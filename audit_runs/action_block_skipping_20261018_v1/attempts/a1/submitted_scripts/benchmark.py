"""Run one method in a fresh process; artifacts are never substituted for measurements."""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time
import traceback

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from runtime import ActionLoop, GraphLoop, TimedLoop, adapt_infer, schedule_counts

ROOT = Path(__file__).resolve().parent


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, default=str)+'\n')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def csv_write(path, rows):
    if rows:
        with path.open('w', newline='') as f:
            w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


def deviation(a, b):
    assert a.shape == b.shape
    d = a.float()-b.float()
    return dict(shape=str(list(a.shape)), finite=bool(torch.isfinite(a).all()),
                max_abs=float(d.abs().max()), mean_abs=float(d.abs().mean()),
                rmse=float(d.square().mean().sqrt()))


def counters():
    from torch._dynamo.utils import counters as c
    return {str(k): dict(v) for k, v in c.items()}


@torch.inference_mode()
def run(args, out):
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert 'H100' in torch.cuda.get_device_name(0), 'Protocol requires actual H100 hardware'
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import torch._dynamo.config as dc
    dc.cache_size_limit = 64
    dc.accumulated_cache_size_limit = 256
    source_manifest = json.loads((ROOT/'source_manifest.json').read_text())
    for rel, expected in source_manifest['files'].items():
        assert sha(ROOT/rel) == expected, rel
    assets = json.loads((ROOT/'BASE_EXECUTION_MANIFEST.json').read_text())['assets']['robotwin']
    for name in ('checkpoint', 'stats'):
        assert sha(assets[name]) == assets[name+'_sha'], name
    states = [s for s in json.loads((ROOT/'INPUTS.json').read_text())['states']
              if s['episode_rank'] == 1 and s['rollout_phase'] == 'early']
    assert len(states) == 12
    for state in states:
        assert sha(state['file']) == state['observation_sha256']
    with initialize_config_dir(config_dir=str(ROOT/'source/configs'), version_base='1.3'):
        cfg = compose(config_name='sim_robotwin', overrides=[
            'task=robotwin_uncond_3cam_384_release_1e-4', f'ckpt={assets["checkpoint"]}',
            f'EVALUATION.dataset_stats_path={assets["stats"]}', f'EVALUATION.output_dir={out}',
            'EVALUATION.action_horizon=32', 'EVALUATION.num_inference_steps=10',
            'EVALUATION.sigma_shift=5.0', 'EVALUATION.compile_action_infer=false'])
    (out/'CONFIG.yaml').write_text(OmegaConf.to_yaml(cfg))
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda')
    model.load_checkpoint(assets['checkpoint']); model = model.to('cuda').eval()
    assert model.mot.num_layers == len(model.action_expert.blocks) == 30
    assert model.mot.num_heads == 24
    model.mot._ab_selector = None; model.mot._ab_query_collector = None
    kwargs = []
    for state in states:
        with np.load(state['file'], allow_pickle=False) as raw:
            kwargs.append(dict(prompt=str(raw['prompt'].item()),
                input_image=torch.from_numpy(raw['input_image'].copy()).to('cuda', torch.bfloat16),
                proprio=torch.from_numpy(raw['proprio'].copy()).to('cuda', torch.bfloat16),
                initial_noise=torch.from_numpy(raw['initial_noise'].copy()), seed=None,
                action_horizon=32, num_inference_steps=10, sigma_shift=5., rand_device='cpu',
                tiled=False, compile_action_infer=False))
    original = model.infer_action
    loop = ActionLoop(model, args.variant, args.fraction, 'compile' in args.mode)
    saved_schedule = json.loads((ROOT/'skip_schedule.json').read_text())[f'{args.fraction:g}']
    assert [list(row) for row in loop.mask] == saved_schedule['mask_step_by_layer']
    graph = GraphLoop(loop) if 'graph' in args.mode else None
    timer = TimedLoop(graph or loop)
    adapted = adapt_infer(model, timer)
    is_reference = args.mode == 'eager' and args.variant == 'full'
    infer = original if is_reference else adapted
    runtime = dict(method=args.name, execution_mode=args.mode, variant=args.variant,
        requested_skip_fraction=args.fraction, **schedule_counts(loop.mask, args.variant),
        gpu=torch.cuda.get_device_name(0), gpu_inventory=subprocess.check_output([
            'nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.total', '--format=csv,noheader'], text=True).strip(),
        torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        dtype='bfloat16', H=32, N=10, sigma_shift=5., seed='per-state frozen initial_noise',
        parent_git_commit=source_manifest['parent_git_commit'], snapshot_origin=source_manifest['snapshot_origin'],
        source_manifest_sha256=sha(ROOT/'source_manifest.json'), assets=assets,
        benchmark_sha256=sha(__file__), runtime_sha256=sha(ROOT/'runtime.py'),
        compile_options=loop.compile_options if loop.compiled else None,
        compile_fullgraph=True if loop.compiled else None,
        compile_dynamic=False if loop.compiled else None,
        optimization_scope='10-step action loop only; video prefill, text encoder, image VAE unchanged',
        action_timing_scope='10 denoiser calls plus original scheduler updates; graph includes live input copies',
        model_wall_scope='complete model.infer_action, including CPU action output; excludes upstream camera preprocessing, simulator, model loading',
        warmup_per_state=args.warmup, repetitions=args.repeats, coarse_repetitions=2,
        acceptance_threshold=dict(max_abs=.25, rmse=.02, finite=True, shape=[32, model.action_expert.action_dim]),
        threshold_note='Provisional normalized-action numerical tolerance, not a closed-loop quality claim')
    ts, ds = model.infer_action_scheduler.build_inference_schedule(10, model.device, torch.bfloat16, 5.)
    runtime['timesteps'] = ts.float().cpu().tolist(); runtime['deltas'] = ds.float().cpu().tolist()
    dump(out/'runtime_config.json', runtime)
    checks, outputs = [], {}
    reference_path = out.parent/'eager_full'/'actions.npz'
    refs = None if is_reference else np.load(reference_path, allow_pickle=False)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for si, kw in enumerate(kwargs):
        for _ in range(args.warmup):
            output = infer(**kw)['action']
        outputs[str(states[si]['id'])] = output.numpy().copy()
        reference = output if is_reference else torch.from_numpy(refs[str(states[si]['id'])])
        check = dict(method=args.name, state_id=states[si]['id'], check='paired_full_eager', **deviation(output, reference))
        checks.append(check)
        assert check['finite'] and list(output.shape) == [32, model.action_expert.action_dim]
        if is_reference:
            bridge = adapted(**kw)['action']
            bridge_check = dict(method=args.name, state_id=states[si]['id'], check='adapter_vs_original', **deviation(bridge, output))
            checks.append(bridge_check)
            assert bridge_check['max_abs'] == 0, 'Loop substitution changed original Eager math'
            if si == 0:
                for variant in ['bypass', 'cached']:
                    model._audit_runner = ActionLoop(model, variant, 0.)
                    zero = adapted(**kw)['action']
                    zero_check = dict(method=args.name, state_id=states[si]['id'],
                        check=f'{variant}_zero_skip_vs_original', **deviation(zero, output))
                    checks.append(zero_check)
                    assert zero_check['max_abs'] == 0, 'Experimental block path changed Full math'
                model._audit_runner = timer
        print('WARMUP_STATE', args.name, states[si]['id'], flush=True)
    torch.cuda.synchronize()
    runtime['setup_warmup_seconds'] = time.perf_counter()-started
    from torch._dynamo.utils import compile_times
    runtime['compile_times'] = compile_times(repr='str')
    runtime['capture_seconds'] = graph.capture_seconds if graph else 0.
    runtime['capture_count'] = graph.capture_count if graph else 0
    runtime['setup_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
    runtime['setup_peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
    if graph:
        graph.allow_capture = False
        # Deliberately hold all conditioning fixed while changing only action noise.
        # Then hold noise fixed and change the observation. Compare both against eager
        # execution of THIS variant, so skip-induced action error cannot mask stale replay.
        eager_loop = ActionLoop(model, args.variant, args.fraction)
        for label, changed in [('fresh_noise', dict(kwargs[0], initial_noise=-kwargs[0]['initial_noise'])),
                               ('fresh_observation', dict(kwargs[0], input_image=kwargs[1]['input_image'],
                                                          proprio=kwargs[1]['proprio']))]:
            model._audit_runner = timer
            actual = adapted(**changed)['action']
            model._audit_runner = eager_loop
            expected = adapted(**changed)['action']
            record = dict(method=args.name, state_id=states[0]['id'], check=label, **deviation(actual, expected))
            checks.append(record)
            assert record['finite'] and record['rmse'] <= .02 and record['max_abs'] <= .25, record
        model._audit_runner = timer
    csv_write(out/'numerical_checks.csv', checks)
    np.savez(out/'actions.npz', **outputs)
    paired = [x for x in checks if x['check'] == 'paired_full_eager']
    runtime['numerically_valid_full'] = (args.variant == 'full' and all(
        x['finite'] and x['rmse'] <= .02 and x['max_abs'] <= .25 for x in paired))
    runtime['dynamo_before_timing'] = counters()
    torch.cuda.reset_peak_memory_stats()
    rows = []; coarse = []; rng = random.Random(20261018)
    for rep in range(args.repeats):
        order = list(range(len(states))); rng.shuffle(order)
        for si in order:
            torch.cuda.synchronize(); started = time.perf_counter()
            output = infer(**kwargs[si])['action']
            torch.cuda.synchronize(); elapsed = (time.perf_counter()-started)*1000
            rows.append(dict(method=args.name, state_id=states[si]['id'], repeat=rep, wall_ms=elapsed))
            assert torch.equal(output, torch.from_numpy(outputs[str(states[si]['id'])])), 'Repeat changed output/cache leaked'
        csv_write(out/'latency_results.csv', rows)
        print('TIMING_REPEAT', args.name, rep, flush=True)
    timer.enabled = True
    for rep in range(2):
        for si, kw in enumerate(kwargs):
            torch.cuda.synchronize(); started = time.perf_counter()
            action = adapted(**kw)['action']
            torch.cuda.synchronize(); wall = (time.perf_counter()-started)*1000
            coarse.append(dict(method=args.name, state_id=states[si]['id'], repeat=rep,
                instrumented_wall_ms=wall, action_dit_ms=timer.elapsed_ms()))
            assert torch.equal(action, torch.from_numpy(outputs[str(states[si]['id'])]))
    timer.enabled = False
    csv_write(out/'action_latency_results.csv', coarse)
    runtime['dynamo_after_timing'] = counters()
    runtime['steady_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
    runtime['steady_peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
    runtime['graph_breaks'] = counters().get('graph_break', {})
    before = runtime['dynamo_before_timing'].get('stats', {}).get('unique_graphs', 0)
    after = runtime['dynamo_after_timing'].get('stats', {}).get('unique_graphs', 0)
    assert before == after, 'Compilation occurred during steady-state measurement'
    runtime['status'] = 'complete'
    dump(out/'runtime_config.json', runtime)
    dump(out/'COMPLETE.json', dict(samples=len(rows), coarse_samples=len(coarse), numerical_checks=len(checks)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--enable-block-skipping-audit', action='store_true', required=True)
    parser.add_argument('--attempt-dir', type=Path, required=True)
    parser.add_argument('--mode', choices=['eager', 'compile', 'graph', 'compile_graph'], required=True)
    parser.add_argument('--variant', choices=['full', 'bypass', 'cached'], default='full')
    parser.add_argument('--fraction', type=float, choices=[0., .25, .5, .75], default=0.)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--warmup', type=int, default=3)
    args = parser.parse_args()
    assert args.repeats >= 5 and args.warmup >= 3
    assert (args.variant == 'full') == (args.fraction == 0.)
    args.name = f'{args.mode}_{args.variant}' + (f'_{int(args.fraction*100)}' if args.fraction else '')
    out = args.attempt_dir/args.name
    out.mkdir(parents=True, exist_ok=False)
    try:
        run(args, out)
    except BaseException as error:
        dump(out/'FAILURE.json', dict(method=args.name, error=repr(error), traceback=traceback.format_exc()))
        raise
