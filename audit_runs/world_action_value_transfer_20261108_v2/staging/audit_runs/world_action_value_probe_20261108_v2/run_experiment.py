"""V2: one common main-prefix graph, separately executed probe, real total cost.

The route threshold is forced for smoke testing. No value estimator is fitted,
and neither the forced route nor these exposed observations establish SR gains.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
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
from legacy_runtime import adapt_infer, GraphLoop, tensors, signature
from runtime import ActionLoop
from probe_runtime import InteractionSegments

MASK_NAMES = ('exchange1', 'global50')
ARMS = ('whole_low', 'whole_high', 'split_off_low', 'split_off_high',
        'split_on_low', 'split_on_high')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def save_arrays(path, values):
    """Persist diagnostic snapshots before a gate can abort the first state."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **values)
    tmp.replace(path)


def array(value):
    result = value.detach().float().cpu().numpy().copy()
    if result.shape == (1, 32, 14):
        result = result[0].copy()
    assert result.shape == (32, 14) and np.isfinite(result).all()
    return result


def features(value):
    result = value.detach().float().cpu().numpy().copy()
    assert result.shape == (18,) and np.isfinite(result).all()
    assert np.all(result >= 0)
    return result


def errors(value, reference):
    delta = np.asarray(value, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    assert delta.shape == (32, 14) and np.isfinite(delta).all()
    return dict(rmse8=float(np.sqrt(np.mean(delta[:8] ** 2))),
                rmse32=float(np.sqrt(np.mean(delta ** 2))),
                max_abs=float(np.abs(delta).max()))


def backend_gate(value, reference, label, config):
    error = errors(value, reference)
    assert error['rmse32'] <= config['rmse32_max'], (label, error)
    assert error['max_abs'] <= config['max_abs_max'], (label, error)
    return dict(comparison=label, **error)


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    assert len(values) and np.isfinite(values).all() and np.all(values >= 0)
    return dict(median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                samples=values.tolist(), unit='ms')


def clone_tree(value):
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, (tuple, list)):
        return type(value)(clone_tree(item) for item in value)
    assert value is None
    return None


def snapshot(value):
    return [item.detach().clone() for item in tensors(value)]


def assert_unchanged(value, before):
    after = list(tensors(value))
    assert len(after) == len(before)
    assert all(torch.equal(a, b) for a, b in zip(after, before)), 'Input/prefix mutation'


def sync():
    torch.cuda.synchronize()


def compile_counter():
    from torch._dynamo.utils import counters
    return int(counters['stats']['unique_graphs'])


def load_cpu(state):
    assert sha(state['file']) == state['observation_sha256']
    with np.load(state['file'], allow_pickle=False) as raw:
        return dict(prompt=str(raw['prompt'].item()),
                    input_image=torch.from_numpy(raw['input_image'].copy()),
                    proprio=torch.from_numpy(raw['proprio'].copy()),
                    initial_noise=torch.from_numpy(raw['initial_noise'].copy()))


def stage(cpu):
    return dict(prompt=cpu['prompt'], input_image=cpu['input_image'].to('cuda', torch.bfloat16),
                proprio=cpu['proprio'].to('cuda', torch.bfloat16),
                initial_noise=cpu['initial_noise'].clone(), seed=None,
                action_horizon=32, num_inference_steps=10, sigma_shift=5.,
                rand_device='cpu', tiled=False, compile_action_infer=False)


class Capture:
    def __init__(self, model):
        self.loop = ActionLoop(model)
        self.args = None

    def __call__(self, *args):
        self.args = args
        return self.loop(*args)


class Counter:
    def __init__(self, mask):
        self.mask = mask
        self.visits = self.fresh = 0
        self.per_step = [0] * 10

    def __call__(self, step, layer, before, after, residual, skip):
        assert (step, layer) == divmod(self.visits, 30)
        assert bool(skip) == bool(self.mask[step][layer])
        self.visits += 1
        if not skip:
            self.fresh += 1
            self.per_step[step] += 1

    def result(self):
        assert self.visits == 300
        assert self.fresh == sum(not x for row in self.mask for x in row)
        return dict(visits=self.visits, fresh=self.fresh, per_step=self.per_step)


@contextmanager
def count_fresh(model, query_snapshots=None):
    """Observe executed QKV builds in the new eager split path, not just masks."""
    original = model.mot._build_expert_attention_io
    layer_ids = {id(block): i for i, block in enumerate(model.action_expert.blocks)}
    seen = []

    def observe(*args, **kwargs):
        assert not args and id(kwargs['block']) in layer_ids
        layer = layer_ids[id(kwargs['block'])]
        seen.append(layer)
        result = original(**kwargs)
        if query_snapshots is not None and layer == 2:
            query_snapshots.append(tuple(result[i].detach().clone() for i in (0, 1, 2, 4)))
        return result

    model.mot._build_expert_attention_io = observe
    try:
        yield seen
    finally:
        model.mot._build_expert_attention_io = original


def route_tensor(feature, threshold):
    """Untrained smoke gate; +/-infinity forces each branch without label input."""
    score = feature[0] / feature[1].clamp_min(1e-8)
    return (score > threshold).to(torch.int64)


def fp32_signal_reference(model, args, queries, deployment_features):
    """Offline local FP32 reference on captured prefix QKV; never on timed path."""
    assert len(queries) == 2
    heads = model.mot.num_heads
    world_k, world_v, mask = args[3][2], args[4][2], args[5]
    mask = mask[..., :8, :]

    def attend(q, k, v, visibility):
        batch, count, width = q.shape
        depth = width // heads
        q = q.reshape(batch, count, heads, depth).transpose(1, 2).float()
        k = k.reshape(batch, -1, heads, depth).transpose(1, 2).float()
        v = v.reshape(batch, -1, heads, depth).transpose(1, 2).float()
        logits = (q @ k.transpose(-1, -2)) / depth ** .5
        visibility = visibility.to(logits.device)
        if visibility.dtype == torch.bool:
            logits = logits.masked_fill(~visibility, -float('inf'))
        else:
            logits = logits + visibility.float()
        value = logits.softmax(-1) @ v
        return value.transpose(1, 2).reshape(batch, count, width)

    influence = []
    for q, k, v, _gate in queries:
        joint = attend(q[:, :8], torch.cat((world_k, k), 1), torch.cat((world_v, v), 1), mask)
        action = attend(q[:, :8], k, v, mask[..., world_k.shape[1]:])
        influence.append(joint - action)
    gate = queries[1][3][:, :8].float()
    weight = model.action_expert.blocks[2].self_attn.o.weight.float()
    delta = torch.nn.functional.linear(influence[1] - influence[0], weight, bias=None) * gate
    reference_num = float(delta.square().mean().sqrt().item())
    actual_num, denominator = map(float, deployment_features[:2])
    return dict(reference_numerator=reference_num, deployment_numerator=actual_num,
                denominator=denominator,
                numerator_abs_difference=abs(reference_num - actual_num),
                numerator_relative_difference=abs(reference_num - actual_num) / max(abs(reference_num), 1e-8),
                diagnostic_normalized_reference=reference_num / max(denominator, 1e-8),
                diagnostic_normalized_deployment=actual_num / max(denominator, 1e-8),
                scope='FP32 local attention reference, diagnostic floor only; no trained threshold/decision stability claim')


class SplitRunner:
    def __init__(self, prefix, suffixes, selector, high, probe=None):
        self.prefix, self.suffixes, self.selector = prefix, suffixes, selector
        self.probe = probe
        self.expected = int(high)
        self.threshold = torch.tensor(-float('inf') if high else float('inf'), device='cuda')
        self.zero_features = torch.zeros(18, device='cuda', dtype=torch.float32)
        self.last_features = None
        self.last_choice = None
        self.last_payload = None

    def __call__(self, *args):
        state = self.prefix(*args)
        self.last_payload = state[-1]
        self.last_features = self.probe(state[-1]) if self.probe is not None else self.zero_features
        # One scalar host transfer and dispatch, included in all split timings.
        choice = int(self.selector(self.last_features, self.threshold).item())
        assert choice == self.expected, 'Forced diagnostic route failed'
        self.last_choice = choice
        return self.suffixes[choice](state[:-1], *args[1:])


def make_compiled(model, masks):
    segments = InteractionSegments(model, compiled=True)
    main_prefix = segments.main_prefix
    probe_function = segments.probe_features
    prefix_graph = GraphLoop(main_prefix)
    probe_graph = GraphLoop(probe_function)
    suffix_functions = {i: segments.suffix(masks[name]) for i, name in enumerate(MASK_NAMES)}
    suffix_graphs = {i: GraphLoop(fn) for i, fn in suffix_functions.items()}
    selector = torch.compile(route_tensor, fullgraph=True, dynamic=False,
                             options={'triton.cudagraphs': False})
    selector_graph = GraphLoop(selector)
    whole = {label: ActionLoop(model, mask=masks[name], compiled=True)
             for label, name in zip(('whole_low', 'whole_high'), MASK_NAMES)}
    runners = {label: GraphLoop(loop) for label, loop in whole.items()}
    plain = dict(whole)
    for mode in ('off', 'on'):
        for high, label in enumerate(('low', 'high')):
            name = f'split_{mode}_{label}'
            runners[name] = SplitRunner(prefix_graph, suffix_graphs, selector_graph, high,
                                        probe_graph if mode == 'on' else None)
            plain[name] = SplitRunner(main_prefix, suffix_functions, selector, high,
                                      probe_function if mode == 'on' else None)
    assert len({id(runners[name].prefix) for name in ARMS if name.startswith('split_')}) == 1
    assert len({id(plain[name].prefix) for name in ARMS if name.startswith('split_')}) == 1
    graph_registry = dict(runners_whole_low=runners['whole_low'], runners_whole_high=runners['whole_high'],
                          prefix_shared=prefix_graph, probe=probe_graph, selector=selector_graph,
                          suffix_low=suffix_graphs[0], suffix_high=suffix_graphs[1])
    return runners, plain, graph_registry, segments


def measure_action(runner, args, repeats):
    sync()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(repeats):
        runner(*args)
    end.record()
    end.synchronize()
    event = begin.elapsed_time(end) / repeats
    sync()
    start = time.perf_counter()
    for _ in range(repeats):
        runner(*args)
    sync()
    return event, (time.perf_counter() - start) * 1000 / repeats


@torch.inference_mode()
def run_state(model, state, folder, runners, plain, registry, segments, masks, config, identity):
    folder.mkdir(parents=True, exist_ok=False)
    start = time.time()
    cpu = load_cpu(state)
    kw = stage(cpu)
    capture = Capture(model)
    infer = adapt_infer(model, capture)
    model._audit_runner = capture
    reference = array(infer(**kw)['action'])
    np.testing.assert_array_equal(array(model.infer_action(**kw)['action']), reference)
    args = capture.args
    assert len(args) == 8
    original_inputs = snapshot(args)
    eager_fixed, observed_counts = {}, {}
    for label, name in zip(('low', 'high'), MASK_NAMES):
        counter = Counter(masks[name])
        eager_fixed[label] = array(ActionLoop(model, mask=masks[name], observer=counter)(*args))
        observed_counts[label] = counter.result()
    diagnostic_arrays = dict(full_eager=reference, **{f'eager_{k}': v for k, v in eager_fixed.items()})
    diagnostic = dict(state_id=state['state_id'], observed_counts=observed_counts,
                      shared_main_prefix_object=True, separate_probe_graph=True)

    def checkpoint(stage):
        save_arrays(folder / 'gate_snapshots.npz', diagnostic_arrays)
        dump(folder / 'GATE_PROGRESS.json', dict(stage=stage, **diagnostic))

    checkpoint('eager_fixed')
    eager_features, eager_split = {}, {}
    reference_queries = []
    seg = InteractionSegments(model, compiled=False)
    with count_fresh(model, reference_queries) as prefix_calls:
        prefix = seg.main_prefix(*args)
    assert prefix_calls == list(range(30)) + [0, 1, 2]
    assert len(prefix) == 8 and len(prefix[-1]) == 11
    frozen_prefix = snapshot(prefix)
    for i, tensor in enumerate(prefix[-1]):
        diagnostic_arrays[f'payload_eager_{i}'] = tensor.detach().float().cpu().numpy().copy()
    for mode in ('off', 'on'):
        with count_fresh(model) as probe_layer_calls:
            feature = seg.probe_features(prefix[-1]) if mode == 'on' else torch.zeros(18, device=args[0].device)
        eager_features[mode] = features(feature)
        diagnostic_arrays[f'features_eager_{mode}'] = eager_features[mode]
        checkpoint(f'eager_probe_{mode}')
        assert not probe_layer_calls, 'Probe must not rebuild action layer QKV'
        assert_unchanged(prefix, frozen_prefix)
        for label, name in zip(('low', 'high'), MASK_NAMES):
            with count_fresh(model) as suffix_calls:
                action = array(seg.suffix(masks[name])(prefix[:-1], *args[1:]))
            diagnostic_arrays[f'eager_split_{mode}_{label}'] = action
            checkpoint(f'eager_suffix_{mode}_{label}')
            expected_layers = [layer for row in masks[name] for layer, skip in enumerate(row) if not skip]
            assert prefix_calls + suffix_calls == expected_layers
            np.testing.assert_array_equal(action, eager_fixed[label])
            assert_unchanged(prefix, frozen_prefix)
            eager_split[f'{mode}_{label}'] = action
            observed_counts[f'split_{mode}_{label}'] = dict(
                prefix_actual=len(prefix_calls), suffix_actual=len(suffix_calls),
                total_actual=len(prefix_calls) + len(suffix_calls),
                fresh_layer_sequence=prefix_calls + suffix_calls,
                probe_attention_calls=2 if mode == 'on' else 0)
    assert np.count_nonzero(eager_features['off']) == 0
    assert eager_features['on'][1] > 0
    fp32_reference = fp32_signal_reference(model, args, reference_queries, eager_features['on'])
    diagnostic['fp32_reference'] = fp32_reference
    del reference_queries, seg, prefix, frozen_prefix, feature
    assert_unchanged(args, original_inputs)
    # Compile and capture every branch before measuring; input signatures may differ by prompt.
    for graph in registry.values():
        graph.allow_capture = True
    compiled, graphed, compiled_features, plain_features = {}, {}, {}, {}
    backend_checks = []
    for name in ARMS:
        dump(ROOT / 'PROGRESS.json', dict(stage='compile_and_gate', state=state['state_id'], arm=name, time=time.time()))
        compiled[name] = array(plain[name](*args))
        diagnostic_arrays[f'plain_{name}'] = compiled[name]
        if name.startswith('split_'):
            plain_features[name] = features(plain[name].last_features)
            diagnostic_arrays[f'features_plain_{name}'] = plain_features[name]
        label = 'high' if name.endswith('high') else 'low'
        checkpoint(f'plain_first_{name}')
        backend_checks.append(backend_gate(compiled[name], eager_fixed[label], name, config['numeric_gate']))
        diagnostic_arrays[f'plain_repeat_{name}'] = array(plain[name](*args))
        checkpoint(f'plain_repeat_{name}')
        np.testing.assert_array_equal(diagnostic_arrays[f'plain_repeat_{name}'], compiled[name])
        graphed[name] = array(runners[name](*args))
        diagnostic_arrays[f'graph_{name}'] = graphed[name]
        if name.startswith('split_'):
            compiled_features[name] = features(runners[name].last_features)
            diagnostic_arrays[f'features_graph_{name}'] = compiled_features[name]
        checkpoint(f'graph_first_{name}')
        np.testing.assert_array_equal(graphed[name], compiled[name])
        diagnostic_arrays[f'graph_repeat_{name}'] = array(runners[name](*args))
        checkpoint(f'graph_repeat_{name}')
        np.testing.assert_array_equal(diagnostic_arrays[f'graph_repeat_{name}'], graphed[name])
        if name.startswith('split_'):
            np.testing.assert_array_equal(features(runners[name].last_features), compiled_features[name])
            np.testing.assert_array_equal(compiled_features[name], plain_features[name])
    # Probe neutrality is exact within each backend; broad backend gates never waive this.
    probe_errors = {label: errors(graphed[f'split_on_{label}'], graphed[f'split_off_{label}'])
                    for label in ('low', 'high')}
    plain_probe_errors = {label: errors(compiled[f'split_on_{label}'], compiled[f'split_off_{label}'])
                          for label in ('low', 'high')}
    dump(folder / 'NUMERICAL_GATES.json', dict(
        backend_checks=backend_checks, compiled_probe_on_off=probe_errors, graph_probe_on_off=probe_errors,
        plain_compiled_probe_on_off=plain_probe_errors, shared_main_prefix_object=True,
        eager_probe_off_on_exact=True, eager_prefix_suffix_exact=True))
    for label in ('low', 'high'):
        np.testing.assert_array_equal(compiled[f'split_on_{label}'], compiled[f'split_off_{label}'])
        np.testing.assert_array_equal(graphed[f'split_on_{label}'], graphed[f'split_off_{label}'])
        assert np.count_nonzero(compiled_features[f'split_off_{label}']) == 0
    np.testing.assert_array_equal(compiled_features['split_on_low'], compiled_features['split_on_high'])
    # Reuse one live prefix for low/high/low, verifying graph-owned prefix/cache inputs are immutable.
    prefix = registry['prefix_shared'](*args)
    frozen_prefix = snapshot(prefix)
    for i, tensor in enumerate(prefix[-1]):
        diagnostic_arrays[f'payload_graph_{i}'] = tensor.detach().float().cpu().numpy().copy()
    graph_probe_feature = features(registry['probe'](prefix[-1]))
    diagnostic_arrays['features_direct_graph_probe'] = graph_probe_feature
    checkpoint('shared_prefix_probe')
    assert_unchanged(prefix, frozen_prefix)
    np.testing.assert_array_equal(graph_probe_feature, compiled_features['split_on_low'])
    for index in (0, 1, 0):
        got = array(registry['suffix_low' if index == 0 else 'suffix_high'](prefix[:-1], *args[1:]))
        np.testing.assert_array_equal(got, graphed['split_on_low' if index == 0 else 'split_on_high'])
        assert_unchanged(prefix, frozen_prefix)
    # Different data with identical shapes exercises input copies, including world KV buffers.
    other = clone_tree(args)
    other[0].add_(0.125)
    other[3][0].add_(0.125)
    other[4][0].sub_(0.125)
    assert signature(other) == signature(args), 'A-B-A must exercise existing graph signatures'
    before_aba_captures = {name: graph.capture_count for name, graph in registry.items()}
    for name in ARMS:
        expected_other = array(plain[name](*other))
        diagnostic_arrays[f'aba_plain_b_{name}'] = expected_other
        if name.startswith('split_'):
            diagnostic_arrays[f'aba_plain_b_features_{name}'] = features(plain[name].last_features)
        got_other = array(runners[name](*other))
        diagnostic_arrays[f'aba_graph_b_{name}'] = got_other
        if name.startswith('split_'):
            diagnostic_arrays[f'aba_graph_b_features_{name}'] = features(runners[name].last_features)
        got_original = array(runners[name](*args))
        diagnostic_arrays[f'aba_graph_a_{name}'] = got_original
        checkpoint(f'aba_{name}')
        assert not np.array_equal(expected_other, graphed[name]), 'Perturbed input ineffective'
        np.testing.assert_array_equal(got_other, expected_other)
        np.testing.assert_array_equal(got_original, graphed[name])
        if name.startswith('split_'):
            np.testing.assert_array_equal(diagnostic_arrays[f'aba_graph_b_features_{name}'],
                                          diagnostic_arrays[f'aba_plain_b_features_{name}'])
            np.testing.assert_array_equal(features(runners[name].last_features), compiled_features[name])
    assert before_aba_captures == {name: graph.capture_count for name, graph in registry.items()}
    del other
    assert_unchanged(args, original_inputs)

    def infer_call(name, input_kw):
        model._audit_runner = runners[name]
        return infer(**input_kw)['action']

    for name in ARMS:
        for _ in range(config['timing']['warmup']):
            np.testing.assert_array_equal(array(infer_call(name, kw)), graphed[name])
    for graph in registry.values():
        graph.allow_capture = False
    capture_counts = {name: graph.capture_count for name, graph in registry.items()}
    compiler_before = compile_counter()
    rng = np.random.default_rng(20261107 + int(state['id']))
    orders = [rng.permutation(ARMS).tolist() for _ in range(config['timing']['rounds'])]
    timings = {name: dict(action_event=[], action_wall=[], model_wall=[]) for name in ARMS}
    torch.cuda.reset_peak_memory_stats()
    for iteration, order in enumerate(orders):
        for name in order:
            dump(ROOT / 'PROGRESS.json', dict(stage='timing', state=state['state_id'], round=iteration, arm=name, time=time.time()))
            event, wall = measure_action(runners[name], args, config['timing']['action_repeats'])
            timings[name]['action_event'].append(event)
            timings[name]['action_wall'].append(wall)
            sync()
            began = time.perf_counter()
            result = infer_call(name, stage(cpu))
            sync()
            timings[name]['model_wall'].append((time.perf_counter() - began) * 1000)
            np.testing.assert_array_equal(array(result), graphed[name])
    assert capture_counts == {name: graph.capture_count for name, graph in registry.items()}
    assert compile_counter() == compiler_before
    assert_unchanged(args, original_inputs)
    np.testing.assert_array_equal(array(ActionLoop(model)(*args)), reference)
    rows = []
    for name in ARMS:
        label = 'high' if name.endswith('high') else 'low'
        rows.append(dict(arm=name, fresh_calls=165 if label == 'high' else 138,
                         probe_attention_calls=2 if name.startswith('split_on') else 0,
                         full_fidelity=errors(graphed[name], reference),
                         versus_compiled_whole=errors(graphed[name], graphed[f'whole_{label}']),
                         timing={key: stats(value) for key, value in timings[name].items()}))
    signal_difference = compiled_features['split_on_low'] - eager_features['on']
    np.savez_compressed(folder / 'actions_features.npz', full_eager=reference,
                        **{f'eager_{k}': v for k, v in eager_fixed.items()},
                        **{f'graph_{k}': v for k, v in graphed.items()},
                        features_eager=eager_features['on'], features_compiled=compiled_features['split_on_low'])
    metrics = dict(state=state, rows=rows, observed_counts=observed_counts,
        gates=dict(native_capture_exact=True, eager_probe_noninterference_exact=True,
                   eager_continuations_exact=True, actual_prefix_fresh=33,
                   actual_total_fresh=[138, 165], compiled_probe_noninterference_exact=True,
                   plain_compiled_probe_noninterference_exact=True, shared_main_prefix_object=True,
                   separate_probe_payload_immutable=True,
                   compiled_graph_exact=True, low_high_low_prefix_immutable=True,
                   different_input_A_B_A_exact=True, inputs_immutable=True,
                   no_compile_or_capture_during_timing=True),
        features=dict(eager=eager_features['on'].tolist(), compiled=compiled_features['split_on_low'].tolist(),
                      compiled_minus_eager=signal_difference.tolist(),
                      fp32_reference=fp32_reference,
                      scope='Raw signal only; no fitted epsilon, predictor or calibrated budget threshold'),
        signed_gain_eager=errors(eager_fixed['low'], reference)['rmse8'] - errors(eager_fixed['high'], reference)['rmse8'],
        backend_checks=backend_checks, timing_orders=orders,
        graphs={name: dict(captures=graph.capture_count, capture_seconds=graph.capture_seconds,
                          signatures=len(graph.entries)) for name, graph in registry.items()},
        memory=dict(probe_projection_resident_bytes=segments.projection_weight_fp32.numel() * segments.projection_weight_fp32.element_size(),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved()),
        elapsed_seconds=time.time() - start, **identity)
    dump(folder / 'metrics.json', metrics)
    dump(folder / 'COMPLETE.json', dict(state_id=state['state_id'], **identity,
        files={name: sha(folder / name) for name in ('actions_features.npz', 'metrics.json', 'NUMERICAL_GATES.json',
                                                   'gate_snapshots.npz', 'GATE_PROGRESS.json')}))
    model._audit_runner = None
    print('STATE_COMPLETE', state['state_id'], time.time() - start, flush=True)


def build_summary(out, cohort, identity):
    metrics = [read(out / 'states' / f"state_{int(state['id']):05d}" / 'metrics.json') for state in cohort]
    means = {}
    for arm in ARMS:
        rows = [next(row for row in state['rows'] if row['arm'] == arm) for state in metrics]
        means[arm] = {key: float(np.mean([row['timing'][key]['median'] for row in rows]))
                      for key in ('action_event', 'action_wall', 'model_wall')}
    high_fraction = (150 - 138) / (165 - 138)
    modeled = {}
    for key in ('action_wall', 'model_wall'):
        mix = (1 - high_fraction) * means['split_on_low'][key] + high_fraction * means['split_on_high'][key]
        modeled[key] = dict(forced_branch_weighted_estimate=mix,
                           fixed_high=means['whole_high'][key],
                           estimated_saving_vs_high=means['whole_high'][key] - mix)
    summary = dict(states=len(metrics), all_smoke_gates_passed=True, mean_of_state_medians_ms=means,
                   illustrative_target150_mixture=modeled,
                   interpretation='Mixture is a weighted cost estimate, not an executed adaptive policy or SR result.',
                   predictor_fitted=False, dynamic_sr_measured=False, **identity)
    dump(out / 'SUMMARY.json', summary)
    lines = ['# 世界动作交互探针 v2 共享主前缀烟测', '',
             '8个已暴露开发状态；两档ACS固定。未训练预算预测器，未运行动态闭环SR。', '',
             '逐状态门禁通过：原生捕获、eager探针开关/后缀精确一致、真实33次前缀与138/165总调用、compiled探针开关精确一致、不同输入A-B-A和共享前缀low-high-low、计时中无编译/图捕获。', '',
             '| 路径 | action wall ms | 整个 infer_action wall ms |', '|---|---:|---:|']
    for arm in ARMS:
        lines.append(f"| {arm} | {means[arm]['action_wall']:.4f} | {means[arm]['model_wall']:.4f} |")
    lines += ['', '数值为8状态各7轮中位数的均值。整调用含CPU已解码输入搬运、原生world prefill、前缀/探针/强制门控标量同步/后缀及CPU动作返回；不含模型加载、磁盘解码、编译或模拟器。', '',
              'split off/on复用同一主前缀图，差值衡量独立探针的增量；split off与whole的差包含分图、payload导出及分派开销，数值差另行记录。强制门控通过正负无穷阈值覆盖两条路径，不是拟合后的计算价值策略。', '',
              '目标150的加权耗时估计、逐状态尾时延和原始样本见SUMMARY.json与各状态metrics.json。不得将估计当作已实现动态收益。']
    (out / 'REPORT_ZH.md').write_text('\n'.join(lines) + '\n')
    dump(out / 'COMPLETE.json', dict(**identity, states=8,
         files={name: sha(out / name) for name in ('SUMMARY.json', 'REPORT_ZH.md')}))


@torch.inference_mode()
def run(out):
    from seal import main as verify_manifest
    verify_manifest(check=True)
    for name in ('model_io', 'legacy_runtime', 'runtime', 'protocol'):
        assert Path(sys.modules[name].__file__).resolve() == BASE / f'{name}.py'
    out.mkdir(parents=True, exist_ok=False)
    config = read(ROOT / 'PROTOCOL.json')
    cohort = read(ROOT / 'COHORT.json')['states']
    schedules = read(ROOT / 'SCHEDULES.json')
    masks = {arm['name']: arm['mask'] for arm in schedules['arms']}
    assert len(cohort) == 8 and len({s['state_id'] for s in cohort}) == 8
    for name, count in zip(MASK_NAMES, (138, 165)):
        assert sum(not x for row in masks[name] for x in row) == count
        assert not any(masks[name][0]) and not any(masks[name][1][:3])
    identity = dict(manifest_sha256=sha(ROOT / 'MANIFEST.json'),
                    cohort_sha256=sha(ROOT / 'COHORT.json'), protocol_sha256=sha(ROOT / 'PROTOCOL.json'),
                    schedules_sha256=sha(ROOT / 'SCHEDULES.json'))
    dump(out / 'STARTED.json', dict(started=time.time(), **identity))
    model, metadata = load_model(out)
    import torch._dynamo.config as dynamo_config
    dynamo_config.cache_size_limit = 256
    dynamo_config.accumulated_cache_size_limit = 1024
    dump(out / 'RUNTIME.json', dict(**metadata, **identity, development_only=True,
         predictor_fitted=False, sr_measured=False, selector='forced thresholds +/-inf; scalar GPU-to-CPU dispatch',
         wall_scope='Decoded CPU input staging through native infer_action to CPU action return; upstream remains eager'))
    runners, plain, registry, segments = make_compiled(model, masks)
    for state in cohort:
        run_state(model, state, out / 'states' / f"state_{int(state['id']):05d}",
                  runners, plain, registry, segments, masks, config, identity)
    build_summary(out, cohort, identity)
    dump(ROOT / 'PROGRESS.json', dict(stage='complete', output=str(out), time=time.time()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--attempt', required=True)
    options = parser.parse_args()
    assert options.attempt.replace('-', '').replace('_', '').isalnum()
    out = ROOT / 'attempts' / options.attempt
    try:
        run(out)
    except BaseException as exc:
        if out.exists():
            dump(out / 'FAILED.json', dict(error=repr(exc), traceback=traceback.format_exc(), time=time.time()))
        raise


if __name__ == '__main__':
    main()
