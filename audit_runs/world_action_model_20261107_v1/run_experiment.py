"""Frozen eight-state model screening; only action loops are compiled and graphed.

All upstream inference stays native. Timed full calls include staging decoded
CPU observations, image/text/video preparation, action input copies and CPU
action return. Disk reads, initialization, compilation and warmup are excluded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'
sys.path.insert(1, str(BASE))
from model_io import load_model
from legacy_runtime import adapt_infer, GraphLoop, tensors
from runtime import ActionLoop as ResidualLoop
from world_runtime import WorldActionLoop

ARMS = ('native_full', 'no_mask_full', 'worldcache2_terminal',
        'worldcache4_terminal', 'global50', 'exchange138')
REFRESH2 = (0, 2, 4, 6, 8, 9)
REFRESH4 = (0, 4, 8, 9)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(path)


def verify():
    manifest = read(ROOT/'MANIFEST.json')
    for name, expected in manifest['files'].items():
        assert sha(ROOT/name) == expected, name
    for module in ('model_io', 'legacy_runtime', 'runtime', 'protocol'):
        assert Path(sys.modules[module].__file__).resolve() == BASE/f'{module}.py', module
    print('MANIFEST_VERIFIED', len(manifest['files']), flush=True)
    return sha(ROOT/'MANIFEST.json')


def array(value):
    # Graph-owned outputs must be detached and copied before any replay.
    result = value.detach().float().cpu().numpy().copy()
    if result.shape == (1, 32, 14):
        result = result[0].copy()
    assert result.shape == (32, 14) and np.isfinite(result).all(), result.shape
    return result


def error(value, reference):
    d = np.asarray(value, dtype=np.float64)-np.asarray(reference, dtype=np.float64)
    assert d.shape == (32, 14) and np.isfinite(d).all()
    return dict(rmse8=float(np.sqrt(np.mean(d[:8]**2))),
                rmse32=float(np.sqrt(np.mean(d**2))),
                max_abs8=float(np.abs(d[:8]).max()), max_abs=float(np.abs(d).max()))


def gate(value, reference, label, config):
    e = error(value, reference)
    assert e['rmse32'] <= config.get('rmse32_max', .02), (label, e)
    assert e['max_abs'] <= config.get('max_abs_max', .25), (label, e)
    return dict(passed=True, comparison=label, **e)


def stats(values):
    x = np.asarray(values, dtype=np.float64)
    assert len(x) and np.isfinite(x).all() and (x >= 0).all()
    return dict(median=float(np.median(x)), p95=float(np.percentile(x, 95)),
                minimum=float(x.min()), maximum=float(x.max()), samples=x.tolist(), unit='ms')


def sync():
    torch.cuda.synchronize()


def compile_counter():
    from torch._dynamo.utils import counters
    return int(counters['stats']['unique_graphs'])


def load_cpu_inputs(state):
    assert sha(state['file']) == state['observation_sha256']
    with np.load(state['file'], allow_pickle=False) as raw:
        return dict(prompt=str(raw['prompt'].item()),
                    input_image=torch.from_numpy(raw['input_image'].copy()),
                    proprio=torch.from_numpy(raw['proprio'].copy()),
                    initial_noise=torch.from_numpy(raw['initial_noise'].copy()))


def stage(cpu):
    return dict(prompt=cpu['prompt'],
        input_image=cpu['input_image'].to('cuda', torch.bfloat16),
        proprio=cpu['proprio'].to('cuda', torch.bfloat16),
        initial_noise=cpu['initial_noise'].clone(), seed=None,
        action_horizon=32, num_inference_steps=10, sigma_shift=5., rand_device='cpu',
        tiled=False, compile_action_infer=False)


class Capture:
    def __init__(self, model):
        self.loop = ResidualLoop(model)
        self.args = None

    def __call__(self, *args):
        self.args = args
        return self.loop(*args)


class Counter:
    def __init__(self, mask):
        self.mask = np.asarray(mask, dtype=bool)
        self.visits = self.fresh = 0
        self.per_step = [0]*10

    def __call__(self, step, layer, before, after, residual, skip):
        assert (step, layer) == divmod(self.visits, 30)
        assert bool(skip) == bool(self.mask[step, layer])
        self.visits += 1
        if not skip:
            self.fresh += 1; self.per_step[step] += 1

    def result(self):
        assert self.visits == 300 and self.fresh == int((~self.mask).sum())
        return dict(block=self.fresh, joint=self.fresh, world=0, action=0,
                    world_cache_hit=0, whole_block_cache_hit=300-self.fresh,
                    fresh_blocks_per_step=self.per_step)


def make_loops(model, schedules, compiled):
    masks = {a['name']: a['mask'] for a in schedules['arms']}
    return dict(native_full=ResidualLoop(model, compiled=compiled),
        no_mask_full=WorldActionLoop(model, mode='joint_no_mask', compiled=compiled),
        worldcache2_terminal=WorldActionLoop(model, mode='world_cache', refresh_steps=REFRESH2, compiled=compiled),
        worldcache4_terminal=WorldActionLoop(model, mode='world_cache', refresh_steps=REFRESH4, compiled=compiled),
        global50=ResidualLoop(model, mask=masks['global50'], compiled=compiled),
        exchange138=ResidualLoop(model, mask=masks['exchange1'], compiled=compiled),
        fresh_split=WorldActionLoop(model, mode='fresh_split', compiled=compiled))


def measure_action(graph, args, repeats):
    sync()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(repeats):
        graph(*args)
    end.record(); end.synchronize()
    event = begin.elapsed_time(end)/repeats
    sync(); started = time.perf_counter()
    for _ in range(repeats):
        graph(*args)
    sync()
    return event, (time.perf_counter()-started)*1000/repeats


def actual_counts(model, args, schedules, expected_actions):
    result = {}
    masks = {a['name']: a['mask'] for a in schedules['arms']}
    for name, mask in (('native_full', np.zeros((10, 30), dtype=bool)),
                       ('global50', masks['global50']), ('exchange138', masks['exchange1'])):
        counter = Counter(mask)
        output = array(ResidualLoop(model, mask=mask, observer=counter)(*args))
        np.testing.assert_array_equal(output, expected_actions[name])
        result[name] = counter.result()
    for name, mode, refresh in (
        ('no_mask_full', 'joint_no_mask', REFRESH2),
        ('fresh_split', 'fresh_split', REFRESH2),
        ('worldcache2_terminal', 'world_cache', REFRESH2),
        ('worldcache4_terminal', 'world_cache', REFRESH4)):
        loop = WorldActionLoop(model, mode=mode, refresh_steps=refresh, count=True)
        loop.validate_inputs(args)
        output = array(loop(*args))
        np.testing.assert_array_equal(output, expected_actions[name])
        count = dict(loop.counts)
        desired = dict(block=300, joint=300 if mode == 'joint_no_mask' else 0,
            world=0 if mode == 'joint_no_mask' else (300 if mode == 'fresh_split' else 30*len(refresh)),
            action=0 if mode == 'joint_no_mask' else 300,
            world_cache_hit=300-30*len(refresh) if mode == 'world_cache' else 0)
        assert count == desired, (name, count, desired)
        result[name] = count
    return result


@torch.inference_mode()
def run_state(model, state, folder, loops, graphs, schedules, config, identity):
    folder.mkdir(parents=True, exist_ok=False)
    started = time.time()
    cpu = load_cpu_inputs(state)
    kw = stage(cpu)
    capture = Capture(model)
    infer = adapt_infer(model, capture)
    model._audit_runner = capture
    captured_reference = array(infer(**kw)['action'])
    args = capture.args
    assert args is not None and len(args) == 8
    native_unmodified = array(model.infer_action(**kw)['action'])
    np.testing.assert_array_equal(captured_reference, native_unmodified)
    immutable = [x.detach().clone() for x in tensors(args)]
    eager_loops = make_loops(model, schedules, compiled=False)
    for loop in (*loops.values(), *eager_loops.values()):
        if isinstance(loop, WorldActionLoop):
            loop.validate_inputs(args)
    eager = {name: array(loop(*args)) for name, loop in eager_loops.items()}
    np.testing.assert_array_equal(eager['native_full'], captured_reference)
    checks = dict(captured_native_exact=True, numerical_gates=[], cache_reset_exact={}, graph_vs_compiled_exact={})
    threshold = config.get('numeric_gate', {})
    for name in ('no_mask_full', 'fresh_split'):
        checks['numerical_gates'].append(gate(eager[name], eager['native_full'], f'eager {name} vs native', threshold))
    counts = actual_counts(model, args, schedules, eager)
    compiled, graph_actions = {}, {}
    # Gate compilation and capture before any timing or approximate quality claim.
    for name in (*ARMS, 'fresh_split'):
        dump(ROOT/'PROGRESS.json', dict(state=state['state_id'], stage='compile_and_gate', arm=name, time=time.time()))
        compiled[name] = array(loops[name](*args))
        checks['numerical_gates'].append(gate(compiled[name], eager[name], f'compiled {name} vs eager same arm', threshold))
        repeat = array(loops[name](*args))
        np.testing.assert_array_equal(repeat, compiled[name])
        graphs[name].allow_capture = True
        graph_actions[name] = array(graphs[name](*args))
        np.testing.assert_array_equal(graph_actions[name], compiled[name])
        np.testing.assert_array_equal(array(graphs[name](*args)), graph_actions[name])
        checks['cache_reset_exact'][name] = True
        checks['graph_vs_compiled_exact'][name] = True
    for name in ('no_mask_full', 'fresh_split'):
        checks['numerical_gates'].append(gate(graph_actions[name], graph_actions['native_full'],
                                             f'graph {name} vs graph native', threshold))
    # Every call explicitly binds its runner: adapt_infer uses a shared model attribute.
    def infer_call(name, input_kw):
        model._audit_runner = graphs[name]
        return infer(**input_kw)['action']
    warmup = int(config.get('timing', {}).get('warmup', 2))
    for name in ARMS:
        for _ in range(warmup):
            got = array(infer_call(name, kw))
            np.testing.assert_array_equal(got, graph_actions[name])
    for graph in graphs.values():
        graph.allow_capture = False
    graph_counts = {n: g.capture_count for n, g in graphs.items()}
    compiled_before = compile_counter()
    rounds = int(config.get('timing', {}).get('rounds', 7))
    repeats = int(config.get('timing', {}).get('action_repeats', 3))
    assert rounds >= 3 and repeats >= 1
    rng = np.random.default_rng(20261107+int(state['id']))
    order = [rng.permutation(ARMS).tolist() for _ in range(rounds)]
    values = {name: dict(action_event=[], action_wall=[], model_wall=[]) for name in ARMS}
    staging = []
    torch.cuda.reset_peak_memory_stats()
    for iteration, names in enumerate(order):
        sync(); staging_started = time.perf_counter()
        staged = stage(cpu); sync()
        staging.append((time.perf_counter()-staging_started)*1000)
        del staged
        for name in names:
            dump(ROOT/'PROGRESS.json', dict(state=state['state_id'], stage='timing', round=iteration,
                                             arm=name, time=time.time()))
            event, wall = measure_action(graphs[name], args, repeats)
            values[name]['action_event'].append(event); values[name]['action_wall'].append(wall)
            sync(); t = time.perf_counter()
            result = infer_call(name, stage(cpu))
            sync()
            values[name]['model_wall'].append((time.perf_counter()-t)*1000)
            np.testing.assert_array_equal(array(result), graph_actions[name])
    assert {n:g.capture_count for n,g in graphs.items()} == graph_counts, 'Capture during timing'
    assert compile_counter() == compiled_before, 'Compilation during timing'
    for before, after in zip(immutable, tensors(args)):
        assert torch.equal(before, after), 'Shared action input or world KV mutated'
    np.testing.assert_array_equal(array(ResidualLoop(model)(*args)), captured_reference)
    checks.update(inputs_immutable=True, native_after_exact=True,
                  no_capture_during_timing=True, no_compile_during_timing=True)
    rows = []
    for name in ARMS:
        relative = {ref: error(graph_actions[name], graph_actions[ref]) for ref in ('native_full','no_mask_full','fresh_split')}
        floor = error(graph_actions['fresh_split'], graph_actions['native_full'])
        cache_delta = relative['fresh_split']['rmse8']
        rows.append(dict(arm=name, actual_counts=counts[name], errors=relative,
            numerical_floor_confounded=(name.startswith('worldcache') and floor['rmse8'] > 0 and floor['rmse8'] >= cache_delta),
            timing={key:stats(value) for key,value in values[name].items()}))
    actions = {f'graph__{k}':v for k,v in graph_actions.items()}
    actions.update({f'eager__{k}':v for k,v in eager.items()})
    actions.update({f'compiled__{k}':v for k,v in compiled.items()})
    np.savez_compressed(folder/'actions.npz', **actions)
    metrics = dict(state=state, rows=rows, checks=checks, gate_counts=counts['fresh_split'],
        numerical_floor={n:error(graph_actions[n], graph_actions['native_full']) for n in ('no_mask_full','fresh_split')},
        input_staging_ms=stats(staging), timing_orders=order,
        graphs={n:dict(count=g.capture_count, capture_seconds=g.capture_seconds, signatures=len(g.entries)) for n,g in graphs.items()},
        memory=dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved()),
        elapsed_seconds=time.time()-started, **identity)
    dump(folder/'metrics.json', metrics)
    dump(folder/'COMPLETE.json', dict(state_id=state['state_id'], completed=time.time(), **identity,
        files={name:sha(folder/name) for name in ('actions.npz','metrics.json')}))
    model._audit_runner = None
    print('STATE_COMPLETE', state['state_id'], time.time()-started, flush=True)


@torch.inference_mode()
def run(out):
    digest = verify()
    out.mkdir(parents=True, exist_ok=False)
    config = read(ROOT/'PROTOCOL.json'); cohort = read(ROOT/'COHORT.json')['states']
    schedules = read(ROOT/'SCHEDULES.json')
    assert len(cohort) == 8 and len({s['state_id'] for s in cohort}) == 8
    identity = dict(manifest_sha256=digest, cohort_sha256=sha(ROOT/'COHORT.json'),
                    protocol_sha256=sha(ROOT/'PROTOCOL.json'), schedules_sha256=sha(ROOT/'SCHEDULES.json'))
    dump(out/'STARTED.json', dict(started=time.time(), **identity))
    model, metadata = load_model(out)
    metadata.update(scope='Only action loops compiled+CUDA Graph; native eager image/text/video upstream',
        wall_scope='Decoded CPU input staging through full infer_action to CPU action; disk decode excluded',
        prompt_cache_added=False, sr_measured=False, development_only=True,
        aten_flash_schema=str(torch.ops.aten._scaled_dot_product_flash_attention.default._schema), **identity)
    dump(out/'RUNTIME.json', metadata)
    loops = make_loops(model, schedules, compiled=True)
    graphs = {name:GraphLoop(loop) for name,loop in loops.items()}
    for state in cohort:
        run_state(model, state, out/'states'/f"state_{int(state['id']):05d}", loops, graphs,
                  schedules, config, identity)
    from report import build
    build(out)
    dump(ROOT/'PROGRESS.json', dict(stage='complete', time=time.time(), output=str(out)))


def main():
    p = argparse.ArgumentParser(); p.add_argument('--attempt', required=True)
    a = p.parse_args()
    assert a.attempt.replace('-','').replace('_','').isalnum()
    out = ROOT/'attempts'/a.attempt
    try:
        run(out)
    except BaseException as exc:
        if out.exists():
            dump(out/'FAILED.json', dict(error=repr(exc), traceback=traceback.format_exc(), time=time.time()))
        raise


if __name__ == '__main__':
    main()
