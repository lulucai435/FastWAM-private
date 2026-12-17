"""Development-only paired feature/label collection on one compiled backend.

Every feature is saved before any candidate suffix or Full label is evaluated.
All three action outputs continue the same shared prefix. No old test is read.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
V2 = ROOT.parent / 'world_action_value_probe_20261108_v2'
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'
sys.path[1:1] = [str(V2), str(BASE)]
import run_experiment as smoke
from legacy_runtime import GraphLoop, adapt_infer, signature
from model_io import load_model
from runtime import ActionLoop
from validation_runtime import ValidationSegments

ARM_NAMES = ('terminal97', 'global50', 'full')
FEATURE_KEYS = ('input', 'prefix', 'motion', 'interaction_raw', 'world_raw', 'residual_raw')
FEATURE_SHAPES = dict(input=(14,), prefix=(19,), motion=(8,), interaction_raw=(2,),
                      world_raw=(2,), residual_raw=(2,))
GATE_IDS = (0, 48, 96)
read, dump, sha, array = smoke.read, smoke.dump, smoke.sha, smoke.array


def save_npz(path, **values):
    path = Path(path)
    temp = path.with_suffix('.npz.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f, **values)
    temp.replace(path)


def vector(tensor, shape):
    value = tensor.detach().float().cpu().numpy().copy()
    assert value.shape == shape and np.isfinite(value).all(), (shape, value)
    return value


def visible_world(args):
    mask = args[5][..., :8, :args[4][2].shape[1]]
    visible = mask if mask.dtype == torch.bool else torch.isfinite(mask)
    # Visibility only, never the action Q or attention scores.
    visible = visible.reshape(-1, visible.shape[-1]).any(dim=0)
    assert bool(visible.any().item()), 'No visible world tokens'
    return visible


class CaptureOnly:
    def __init__(self):
        self.args = None

    def __call__(self, *args):
        self.args = args
        return args[0]


def get_features(prefix, args, proprio, probe, control):
    raw = probe(prefix[7])
    h, motion, residual, world = control(prefix[8], args[4][2], visible_world(args))
    result = dict(input=np.asarray(proprio, dtype=np.float32).reshape(14).copy(),
                  prefix=vector(h, (19,)), motion=vector(motion, (8,)),
                  interaction_raw=vector(raw, (18,))[:2].copy(),
                  residual_raw=vector(residual, (2,)), world_raw=vector(world, (2,)))
    for key, value in result.items():
        assert value.shape == FEATURE_SHAPES[key] and np.isfinite(value).all()
    for key in ('interaction_raw', 'residual_raw', 'world_raw'):
        assert np.all(result[key] >= 0) and result[key][1] > 0, key
    return result


def eager_gate(model, args, masks, folder, kwargs, proprio):
    """Gate the new metadata-export path against independent frozen ACS math."""
    seg = ValidationSegments(model, compiled=False)
    with smoke.count_fresh(model) as prefix_calls:
        state = seg.main_prefix(*args)
    assert prefix_calls == list(range(30)) + [0, 1, 2]
    frozen = smoke.snapshot(state)
    features = get_features(state, args, proprio,
                            seg.probe_features, seg.control_features)
    smoke.assert_unchanged(state, frozen)
    actions, counts = {}, {}
    for name in ARM_NAMES:
        with smoke.count_fresh(model) as suffix_calls:
            actions[name] = array(seg.suffix(masks[name])(state[:7], *args[1:]))
        expected = [i for row in masks[name] for i, skip in enumerate(row) if not skip]
        assert prefix_calls + suffix_calls == expected
        independent = array(ActionLoop(model, mask=masks[name])(*args))
        save_npz(folder / f'eager_gate_{name}.npz', resumed=actions[name], independent=independent)
        np.testing.assert_array_equal(actions[name], independent)
        smoke.assert_unchanged(state, frozen)
        counts[name] = dict(prefix_actual=33, suffix_actual=len(suffix_calls), total_actual=len(expected))
    native = array(model.infer_action(**kwargs)['action'])
    np.testing.assert_array_equal(native, actions['full'])
    save_npz(folder / 'eager_features.npz', **features)
    return actions, counts


def graph_state(prefix_graph, args):
    state = prefix_graph(*args)
    assert len(state) == 9 and len(state[7]) == 11 and len(state[8]) == 5
    return state


@torch.inference_mode()
def collect(out):
    from seal import verify
    verify()
    assert Path(smoke.__file__).resolve() == V2 / 'run_experiment.py'
    for name in ('model_io', 'runtime', 'legacy_runtime', 'protocol'):
        assert Path(sys.modules[name].__file__).resolve() == BASE / f'{name}.py'
    cohort = read(ROOT / 'COHORT.json')['rows']
    assert len(cohort) == 144 and {s['split'] for s in cohort} == {'train', 'validation'}
    assert sum(s['split'] == 'train' for s in cohort) == 96
    masks = {a['name']: a['mask'] for a in read(ROOT / 'SCHEDULES.json')['arms']}
    assert tuple(sum(not b for row in masks[n] for b in row) for n in ARM_NAMES) == (97, 165, 300)
    identity = dict(manifest_sha256=sha(ROOT / 'MANIFEST.json'), cohort_sha256=sha(ROOT / 'COHORT.json'),
                    protocol_sha256=sha(ROOT / 'PROTOCOL.json'), schedules_sha256=sha(ROOT / 'SCHEDULES.json'))
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'STARTED.json').exists():
        previous = read(out / 'STARTED.json')
        assert all(previous[k] == v for k, v in identity.items())
    started = time.time()
    dump(out / 'STARTED.json', dict(started=started, **identity))
    model, metadata = load_model(out)
    from video_policy import PrefillGraph, PromptCache
    model.mot.prefill_video_cache_tensor = PrefillGraph(model.mot.prefill_video_cache_tensor)
    model.encode_prompt = PromptCache(model.encode_prompt)
    import torch._dynamo.config as config
    config.cache_size_limit = 256
    config.accumulated_cache_size_limit = 1024
    dump(out / 'RUNTIME.json', dict(**metadata, **identity, development_only=True,
        compiled_same_prefix_labels=True, fresh_compiled_video_prefill=True,
        deployment_latency_measured=False, sr_measured=False))
    segments = ValidationSegments(model, compiled=True)
    prefix_fn = segments.main_prefix
    prefix_graph = GraphLoop(prefix_fn)
    probe_graph = GraphLoop(segments.probe_features)
    control_graph = GraphLoop(segments.control_features)
    suffix_plain = {n: segments.suffix(masks[n]) for n in ARM_NAMES}
    suffix_graph = {n: GraphLoop(fn) for n, fn in suffix_plain.items()}
    whole_graph = {n: GraphLoop(ActionLoop(model, mask=masks[n], compiled=True)) for n in ARM_NAMES}
    capture = CaptureOnly()
    infer = adapt_infer(model, capture)
    collected, all_errors8, all_errors32 = [], [], []
    feature_lists = {k: [] for k in FEATURE_KEYS}
    backend_limits = dict(rmse32_max=.02, max_abs_max=.25)
    live_gate_passed = False
    for row in cohort:
        model._audit_runner = capture
        folder = out / 'states' / f"{int(row['id']):05d}"
        if (folder / 'COMPLETE.json').exists():
            receipt = read(folder / 'COMPLETE.json')
            assert all(receipt[k] == v for k, v in identity.items())
            for filename, digest in receipt['files'].items():
                assert sha(folder / filename) == digest
            with np.load(folder / 'FEATURES.npz', allow_pickle=False) as saved:
                for key in FEATURE_KEYS: feature_lists[key].append(saved[key].copy())
            with np.load(folder / 'LABELS.npz', allow_pickle=False) as saved:
                all_errors8.append(saved['errors_rmse8'].copy())
                all_errors32.append(saved['errors_rmse32'].copy())
            collected.append(row)
            print('STATE_RESUMED', row['state_id'], flush=True)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        began = time.time()
        dump(out / 'PROGRESS.json', dict(stage='upstream', state_id=row['state_id'],
                                        completed=len(collected), total=len(cohort), time=time.time()))
        cpu = smoke.load_cpu(row)
        kw = smoke.stage(cpu)
        infer(**kw)
        args = capture.args
        frozen_inputs = smoke.snapshot(args)
        is_gate = not live_gate_passed or int(row['id']) in GATE_IDS
        dump(out / 'PROGRESS.json', dict(stage='prefix_features', state_id=row['state_id'],
                                        completed=len(collected), total=len(cohort), time=time.time()))
        state = graph_state(prefix_graph, args)
        frozen_prefix = smoke.snapshot(state)
        features = get_features(state, args, cpu['proprio'].numpy(), probe_graph, control_graph)
        # Snapshot before any candidate or Full suffix is evaluated.
        save_npz(folder / 'FEATURES.npz', **features)
        dump(folder / 'FEATURES_COMPLETE.json', dict(state_id=row['state_id'],
            features_sha256=sha(folder / 'FEATURES.npz'), before_compiled_candidate_or_full_labels=True,
            eager_diagnostic_gate_ran_before_features=False, selector_inputs_contain_labels=False))
        smoke.assert_unchanged(state, frozen_prefix)
        eager, counts = eager_gate(model, args, masks, folder, kw, cpu['proprio'].numpy()) if is_gate else ({}, {})
        smoke.assert_unchanged(state, frozen_prefix)
        actions, numerical = {}, {}
        for name in ARM_NAMES:
            dump(out / 'PROGRESS.json', dict(stage='suffix', arm=name, state_id=row['state_id'],
                                            completed=len(collected), total=len(cohort), time=time.time()))
            actions[name] = array(suffix_graph[name](state[:7], *args[1:]))
            save_npz(folder / 'actions_partial.npz', **actions)
            # Optional readouts are read-only: rerun each continuation without readouts.
            np.testing.assert_array_equal(array(suffix_graph[name](state[:7], *args[1:])), actions[name])
            smoke.assert_unchanged(state, frozen_prefix)
            if is_gate:
                plain = array(suffix_plain[name](state[:7], *args[1:]))
                np.testing.assert_array_equal(plain, actions[name])
                original = array(whole_graph[name](*args))
                numerical[name] = dict(
                    versus_eager=smoke.backend_gate(actions[name], eager[name], name, backend_limits),
                    versus_whole_compiled=smoke.errors(actions[name], original))
                save_npz(folder / f'backend_gate_{name}.npz', split=actions[name], whole=original, eager=eager[name])
        error8 = np.asarray([smoke.errors(actions[n], actions['full'])['rmse8'] for n in ARM_NAMES[:2]])
        error32 = np.asarray([smoke.errors(actions[n], actions['full'])['rmse32'] for n in ARM_NAMES[:2]])
        if is_gate:
            # Same main prefix and same suffix callables are used for every feature setting.
            state_off = graph_state(prefix_graph, args)
            for name in ARM_NAMES:
                np.testing.assert_array_equal(array(suffix_graph[name](state_off[:7], *args[1:])), actions[name])
            state_plain = prefix_fn(*args)
            plain_features = get_features(state_plain, args, cpu['proprio'].numpy(),
                                           segments.probe_features, segments.control_features)
            save_npz(folder / 'plain_features.npz', **plain_features)
            for k in FEATURE_KEYS:
                np.testing.assert_array_equal(features[k], plain_features[k])
            for name in ARM_NAMES:
                np.testing.assert_array_equal(array(suffix_plain[name](state_plain[:7], *args[1:])), actions[name])
            # Graph-owned payloads and state must reset when data changes at fixed shapes.
            other = smoke.clone_tree(args)
            other[0].add_(.125)
            other[3][2].add_(.125)
            other[4][2].sub_(.125)
            assert signature(other) == signature(args)
            bplain = prefix_fn(*other)
            bf = get_features(bplain, other, cpu['proprio'].numpy(), segments.probe_features, segments.control_features)
            expected_b = array(suffix_plain['terminal97'](bplain[:7], *other[1:]))
            bgraph = graph_state(prefix_graph, other)
            bgf = get_features(bgraph, other, cpu['proprio'].numpy(), probe_graph, control_graph)
            got_b = array(suffix_graph['terminal97'](bgraph[:7], *other[1:]))
            save_npz(folder / 'ABA.npz', plain_b=expected_b, graph_b=got_b)
            np.testing.assert_array_equal(expected_b, got_b)
            assert not np.array_equal(expected_b, actions['terminal97'])
            for k in FEATURE_KEYS:
                np.testing.assert_array_equal(bf[k], bgf[k])
            again = graph_state(prefix_graph, args)
            af = get_features(again, args, cpu['proprio'].numpy(), probe_graph, control_graph)
            for k in FEATURE_KEYS:
                np.testing.assert_array_equal(af[k], features[k])
            np.testing.assert_array_equal(array(suffix_graph['terminal97'](again[:7], *args[1:])), actions['terminal97'])
            del other, state_plain, bplain, bgraph, state_off, again
        smoke.assert_unchanged(args, frozen_inputs)
        save_npz(folder / 'LABELS.npz', **actions, errors_rmse8=error8, errors_rmse32=error32,
                 signed_gain=error8[0] - error8[1])
        live_gate_passed = live_gate_passed or is_gate
        details = dict(state=row, gates=dict(features_finite=True, feature_reads_immutable=True,
            all_suffix_repeat_exact=True, inputs_immutable=True, extended_gate_state=is_gate,
            exact_readout_on_off=True if is_gate else None,
            plain_graph_exact=True if is_gate else None, different_input_aba_exact=True if is_gate else None),
            actual_counts=counts, backend_diagnostics=numerical,
            label_backend='shared compiled main_prefix + corresponding compiled suffix; same Full backend',
            elapsed_seconds=time.time()-began, **identity)
        dump(folder / 'METRICS.json', details)
        dump(folder / 'COMPLETE.json', dict(state_id=row['state_id'], **identity,
            files={n: sha(folder / n) for n in ('FEATURES.npz', 'FEATURES_COMPLETE.json', 'LABELS.npz', 'METRICS.json')}))
        for k in FEATURE_KEYS:
            feature_lists[k].append(features[k])
        all_errors8.append(error8)
        all_errors32.append(error32)
        collected.append(row)
        print('STATE_COMPLETE', row['state_id'], f'{len(collected)}/{len(cohort)}',
              'gain', float(error8[0]-error8[1]), 'seconds', time.time()-began, flush=True)
        del state, frozen_prefix, frozen_inputs, args, cpu, kw
    dataset = out / 'dataset'
    dataset.mkdir(exist_ok=True)
    save_npz(dataset / 'DATASET.npz', **{k: np.stack(v) for k, v in feature_lists.items()},
             errors_rmse8=np.stack(all_errors8), errors_rmse32=np.stack(all_errors32))
    dump(dataset / 'DATASET.json', dict(rows=collected, **identity, development_only=True,
        arrays_sha256=sha(dataset / 'DATASET.npz'),
        old_test_read=False, closed_loop=False, deployment_latency_measured=False,
        errors_column_order=['terminal97', 'global50'], full_reference='shared-prefix compiled full300',
        feature_shapes={k: list(v) for k, v in FEATURE_SHAPES.items()}, gate_state_ids=list(GATE_IDS),
        state_receipts={r['state_id']: sha(out / 'states' / f"{int(r['id']):05d}" / 'COMPLETE.json') for r in collected}))
    dump(dataset / 'COMPLETE.json', dict(states=len(collected), **identity,
        files={n: sha(dataset/n) for n in ('DATASET.npz', 'DATASET.json')}))
    dump(out / 'COLLECTION_COMPLETE.json', dict(states=len(collected), **identity,
        elapsed_seconds=time.time()-started, dataset_complete_sha256=sha(dataset / 'COMPLETE.json')))
    dump(out / 'PROGRESS.json', dict(stage='collection_complete', completed=144, total=144, time=time.time()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--attempt', required=True)
    options = parser.parse_args()
    assert options.attempt.replace('_', '').replace('-', '').isalnum()
    out = ROOT / 'attempts' / options.attempt
    try:
        collect(out)
    except BaseException as exc:
        if out.exists():
            dump(out / 'FAILED.json', dict(error=repr(exc), traceback=traceback.format_exc(), time=time.time()))
        raise


if __name__ == '__main__':
    main()
