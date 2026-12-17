"""Sealed causal-prefix features and same-input candidate/selector executions.

Development and test collection are separate commands. Test decisions are made
from the 33-block prefix before any candidate error is computed. Every resumed
action must exactly equal an independent fixed-mask ActionLoop execution.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import signal
import time
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'
ALLOCATION_COLLECTOR = ROOT.parent / 'acs_allocation_20261101_v1/collect.py'
SEGMENTS_SOURCE = ROOT.parent / 'global_dynamic_cache_20261025_v1/online_runtime.py'
spec = importlib.util.spec_from_file_location('_frozen_allocation_collect', ALLOCATION_COLLECTOR)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
read, sha, dump, save_npz = prior.read, prior.sha, prior.dump, prior.save_npz
array, error_metrics = prior.array, prior.error_metrics
BASELINE_FILE, BASELINE_NAMES = prior.BASELINE_FILE, prior.BASELINE_NAMES
METHODS = ('input_only', 'prefix_control', 'plus_world', 'motion_gate')
TARGETS = (138, 150)


def verify_manifest(path):
    manifest = read(path)
    assert manifest.get('files')
    pins = {str((Path(path).parent / p).resolve()) if not Path(p).is_absolute() else p: h
            for p, h in manifest['files'].items()}
    required = (Path(__file__).resolve(), ROOT / 'runtime_features.py', ALLOCATION_COLLECTOR,
                prior.PRIOR_COLLECTOR, SEGMENTS_SOURCE, ROOT / 'budget_selectors.py')
    for filename in required:
        assert str(filename) in pins, f'Executable dependency absent from seal: {filename}'
    for filename, expected in pins.items():
        assert sha(filename) == expected, f'Manifest mismatch: {filename}'
    print('MANIFEST_VERIFIED', len(pins), flush=True)
    return sha(path)


def load_arms(path):
    arms = prior.load_arms(path)
    assert all(a['cache_dtype'] == 'bfloat16' for a in arms)
    assert set(BASELINE_NAMES).issubset(a['name'] for a in arms)
    return arms


def load_rows(path, phase, state_ids=None, limit=None):
    assert phase in ('development', 'test_unseen')
    content = read(path)
    rows = content['rows'] if isinstance(content, dict) else content
    allowed = {'train', 'validation', 'gate'} if phase == 'development' else {'test', 'test_unseen'}
    rows = [r for r in rows if r['split'] in allowed]
    if state_ids is not None:
        rows = [r for r in rows if int(r['id']) in state_ids]
    rows = sorted(rows, key=lambda r: (r.get('evaluation_role') != 'reproduction_gate', r['split'], int(r['id'])))
    if limit is not None:
        assert limit > 0
        rows = rows[:limit]
    assert rows and len({(r['split'], int(r['id'])) for r in rows}) == len(rows)
    for row in rows:
        assert re.fullmatch(r'[A-Za-z0-9_-]+', row['split']) and int(row['id']) >= 0
        for field in ('task_index', 'episode_index', 'frame_index', 'file', 'observation_sha256'):
            assert field in row, field
        assert row.get('evaluation_role', 'screen') in ('screen', 'reproduction_gate')
        if row.get('evaluation_role') == 'reproduction_gate':
            assert row['split'] == 'gate' and row.get('archive_dir')
        else:
            assert row['split'] != 'gate'
        # Only phase-selected observations reach the input loader. The separate
        # manifest verifier hashes sealed assets without decoding observations.
        assert sha(row['file']) == row['observation_sha256'], row['file']
    return rows


def load_fit(phase, fit_dir):
    if phase == 'development':
        assert fit_dir is None, 'Development collection must not consume a fitted selector'
        return None, dict(fit_sha256=None, fit_receipt_sha256=None)
    assert fit_dir is not None, 'Test collection requires a frozen development-only fit'
    from budget_selectors import load_frozen_fit
    fit_dir = Path(fit_dir)
    fit = load_frozen_fit(fit_dir)
    assert isinstance(fit, dict)
    receipt = read(fit_dir / 'FIT_COMPLETE.json')
    assert receipt['test_accessed'] is False
    assert receipt['files']['FIT.json'] == sha(fit_dir / 'FIT.json')
    return fit, dict(fit_sha256=sha(fit_dir / 'FIT.json'),
                     fit_receipt_sha256=sha(fit_dir / 'FIT_COMPLETE.json'))


def identity_for(options, fit_identity):
    return dict(manifest_sha256=sha(options.manifest), cohort_sha256=sha(options.cohort),
        schedules_sha256=sha(options.schedules), baseline_schedules_sha256=sha(options.baseline_schedules),
        collector_sha256=sha(__file__), runtime_features_sha256=sha(ROOT / 'runtime_features.py'),
        allocation_collector_sha256=sha(ALLOCATION_COLLECTOR),
        prior_collector_sha256=sha(prior.PRIOR_COLLECTOR), segments_source_sha256=sha(SEGMENTS_SOURCE),
        selector_source_sha256=sha(ROOT / 'budget_selectors.py'), phase=options.phase, **fit_identity)


def checked(folder, identity, row):
    receipt = prior.prior.checked(folder, identity, row)
    if not receipt:
        return False
    state = read(folder / 'STATE.json')
    assert state['input'] == row
    for filename, expected in state['runtime_files'].items():
        assert sha(filename) == expected, filename
    return receipt


def archive_actions(row, baseline_spec):
    assert row.get('archive_format', 'budget_indicators') == 'budget_indicators'
    archived_row = dict(row)
    aliases = {}
    for field in ('id', 'task_index'):
        if f'archive_{field}' in row:
            aliases[field] = dict(current=row[field], archived=row[f'archive_{field}'])
            archived_row[field] = row[f'archive_{field}']
    for field in ('episode_index', 'frame_index', 'observation_sha256'):
        assert archived_row[field] == row[field]
    values, receipt_sha = prior.prior.archive_actions(archived_row, baseline_spec)
    return values, receipt_sha, aliases


def run_independent(model, args, mask):
    import torch
    from runtime import ActionLoop
    original = args[0].clone()
    counter = prior.CallCounter(mask)
    loop = ActionLoop(model, mask=mask, observer=counter)
    try:
        value = array(loop(*args))[0]
        assert value.shape == (32, 14) and np.isfinite(value).all()
        assert torch.equal(args[0], original)
        return value, counter.finish(), counter.per_step
    finally:
        loop.steps.clear()
        loop.observer = None


def action_sha(value):
    value = np.asarray(value)
    assert value.shape == (32, 14) and value.dtype == np.float32
    return hashlib.sha256(value.tobytes(order='C')).hexdigest()


def make_decisions(fit, features, arm_map):
    """This interface has no candidate actions, references, errors, or task IDs."""
    if fit is None:
        return []
    from budget_selectors import predict_one
    rows = []
    for method in METHODS:
        for target in TARGETS:
            selected = predict_one(fit, features, method, target)
            assert isinstance(selected, str) and selected in arm_map
            assert arm_map[selected]['calls'] <= 165, '166-call diagnostics cannot be routed'
            rows.append(dict(method=method, target=target, arm_name=selected))
    return rows


def main(options):
    verify_manifest(options.manifest)
    # Fit validation precedes loading held-out observations for inference.
    fit, fit_identity = load_fit(options.phase, options.fit_dir)
    if fit is not None:
        assert fit['candidate_source_sha256'] == sha(options.schedules), 'Fit candidate bank changed'
        assert fit['runtime_features_sha256'] == sha(ROOT / 'runtime_features.py'), 'Fit feature implementation changed'
    identity = identity_for(options, fit_identity)
    arms = load_arms(options.schedules)
    rows = load_rows(options.cohort, options.phase, options.state_ids, options.limit)
    arm_map = {arm['name']: arm for arm in arms}
    for row in rows:
        prior.select_arms(arms, row)
    output = Path(options.output)
    output.mkdir(parents=True, exist_ok=True)
    pending = [r for r in rows if not checked(output / r['split'] / f'{int(r["id"]):05d}', identity, r)]
    progress_file = ROOT / f'PROGRESS_{options.phase}.json'
    if not pending:
        dump(progress_file, dict(stage='complete', selected=len(rows), completed=len(rows), **identity))
        return

    import torch
    import model_io
    import runtime
    import protocol
    from video_policy import PromptCache
    from runtime_features import FeatureSegments, FEATURE_NAMES, FEATURE_SCOPE, feature_arrays, selector_features
    for module in (model_io, runtime, protocol):
        assert Path(module.__file__).resolve() == BASE / f'{module.__name__}.py', module.__file__
    baseline_spec = read(options.baseline_schedules)
    baseline_masks = [prior.validate_mask(baseline_spec['masks'][baseline_spec['budgets'].index(b)]).tolist()
                      for b in (0, 50, 60)]
    assert [int((~np.asarray(m)).sum()) for m in baseline_masks] == [300, 165, 138]
    runtime_path = output / 'runtimes' / str(uuid.uuid4())
    runtime_path.mkdir(parents=True)
    with torch.inference_mode():
        model, metadata = model_io.load_model(runtime_path)
        model.encode_prompt = PromptCache(model.encode_prompt)
        dump(runtime_path / 'RUNTIME.json', dict(**metadata, **identity, diagnostic_only=True,
            deployment_latency_measured=False, sr_measured=False, feature_scope=FEATURE_SCOPE,
            prefix_calls=33, continuation='Eager BF16; cloned shared prefix; fixed-path exact gates'))
        runtime_files = {str(runtime_path / name): sha(runtime_path / name) for name in ('RUNTIME.json', 'CONFIG.yaml')}
        segments = FeatureSegments(model)
        for index, row in enumerate(pending):
            folder = output / row['split'] / f'{int(row["id"]):05d}'
            folder.mkdir(parents=True, exist_ok=True)
            started = time.monotonic()
            try:
                selected = prior.select_arms(arms, row)
                names = [a['name'] for a in selected]
                keyword_args = model_io.inputs(row)
                capture = prior.Capture(model)
                reference = array(runtime.adapt_infer(model, capture)(**keyword_args)['action'])
                args = capture.args
                initial_noise = args[0].clone()
                native = array(model.infer_action(**keyword_args)['action'])
                np.testing.assert_array_equal(reference, native)
                assert reference.shape == (32, 14) and np.isfinite(reference).all()
                gates = ['Captured Full equals native eager Full exactly']
                with np.load(row['file'], allow_pickle=False) as raw:
                    proprio = raw['proprio'].reshape(14).copy()
                prefix = segments.prefix(*args, proprio=proprio)
                transfer_started = time.perf_counter()
                features = feature_arrays(prefix)
                selector_input = selector_features(features)
                transfer_pack_ms = (time.perf_counter() - transfer_started) * 1000
                feature_hashes = {name: hashlib.sha256(value.tobytes()).hexdigest() for name, value in features.items()}
                torch.testing.assert_close(args[0], initial_noise, rtol=0, atol=0)
                decision_started = time.perf_counter()
                decisions = make_decisions(fit, selector_input, arm_map)
                selector_ms = (time.perf_counter() - decision_started) * 1000
                assert all(d['arm_name'] in names for d in decisions)
                # All decisions have now been fixed without candidate errors.
                resumed, resumed_calls, resumed_steps = {}, {}, {}
                execution_order = list(dict.fromkeys([d['arm_name'] for d in decisions] + names))
                for name in execution_order:
                    value, calls, per_step = segments.continue_from(prefix, arm_map[name]['mask'], *args[1:])
                    value = array(value)[0]
                    assert value.shape == (32, 14) and np.isfinite(value).all()
                    assert calls == arm_map[name]['calls']
                    assert torch.equal(args[0], initial_noise)
                    resumed[name], resumed_calls[name], resumed_steps[name] = value, calls, per_step
                independent, actual_calls, step_calls = {}, [], []
                for arm in selected:
                    value, calls, per_step = run_independent(model, args, arm['mask'])
                    np.testing.assert_array_equal(value, resumed[arm['name']])
                    assert calls == resumed_calls[arm['name']] and per_step == resumed_steps[arm['name']]
                    independent[arm['name']] = value
                    actual_calls.append(calls)
                    step_calls.append(per_step)
                gates.append('Every prefix continuation equals its independent fixed-mask action exactly')
                assert all(hashlib.sha256(value.tobytes()).hexdigest() == feature_hashes[name]
                           for name, value in feature_arrays(prefix).items())
                gates.append('Decision features frozen at33 executed blocks and unchanged by all suffixes')
                baseline_actions = []
                for name, mask in zip(BASELINE_NAMES, baseline_masks):
                    if name in independent:
                        assert arm_map[name]['mask'] == mask
                        value = independent[name]
                    else:
                        value, _, _ = run_independent(model, args, mask)
                    baseline_actions.append(value)
                baseline_actions = np.stack(baseline_actions)
                np.testing.assert_array_equal(baseline_actions[0], reference)
                comparison, archive_sha, aliases = None, None, {}
                if row.get('archive_dir'):
                    old, archive_sha, aliases = archive_actions(row, baseline_spec)
                    comparison = prior.prior.compare_archive(baseline_actions, old)
                    assert all(v['exact'] for v in comparison.values()), comparison
                    gates.append('Fresh Full/G50/G60 equal historical same-input actions exactly')
                replay, replay_calls, _ = run_independent(model, args, baseline_masks[1])
                assert replay_calls == 165
                np.testing.assert_array_equal(replay, baseline_actions[1])
                gates.append('BF16 G50 replay exact after candidate sweep')
                for decision in decisions:
                    name = decision['arm_name']
                    np.testing.assert_array_equal(resumed[name], independent[name])
                    decision.update(calls=resumed_calls[name], prefix_calls=prefix.counter.calls,
                        suffix_calls=resumed_calls[name] - prefix.counter.calls,
                        action_sha256=action_sha(resumed[name]), independent_exact=True)
                if decisions:
                    gates.append('All8 frozen-selector choices precede errors and match actual independent actions')
                actions = np.stack([resumed[name] for name in names])
                # Labels are computed only after the prefix-based choices and their executions.
                metrics = error_metrics(actions, reference)
                save_npz(folder / 'arrays.npz', arm_names=np.asarray(names),
                    cache_dtypes=np.asarray(['bfloat16'] * len(names)), actions=actions, reference=reference,
                    calls=np.asarray(actual_calls, dtype=np.int64), per_step_calls=np.asarray(step_calls, dtype=np.int64),
                    prefix_calls=np.asarray(prefix.counter.calls, dtype=np.int64),
                    suffix_calls=np.asarray(actual_calls, dtype=np.int64) - prefix.counter.calls,
                    baseline_names=np.asarray(BASELINE_NAMES), baseline_actions=baseline_actions,
                    baseline_calls=np.asarray([300, 165, 138], dtype=np.int64), **metrics, **features,
                    coarse_clean0=array(prefix.coarse_clean0)[0],
                    dynamic_methods=np.asarray([d['method'] for d in decisions], dtype=str),
                    dynamic_targets=np.asarray([d['target'] for d in decisions], dtype=np.int64),
                    dynamic_arm_names=np.asarray([d['arm_name'] for d in decisions], dtype=str),
                    dynamic_calls=np.asarray([d['calls'] for d in decisions], dtype=np.int64),
                    dynamic_actions=np.stack([resumed[d['arm_name']] for d in decisions]) if decisions else np.empty((0, 32, 14), dtype=np.float32))
                dump(folder / 'STATE.json', dict(input=row, arm_names=names,
                    cache_dtypes=['bfloat16'] * len(names), actual_calls=actual_calls, per_step_calls=step_calls,
                    prefix_calls=prefix.counter.calls, suffix_calls=[v - prefix.counter.calls for v in actual_calls],
                    feature_names=FEATURE_NAMES, feature_sha256=feature_hashes, feature_scope=FEATURE_SCOPE,
                    decision_cutoff=dict(step=1, layer=2, zero_based=True, executed_blocks=33),
                    dynamic_decisions=decisions, decisions_before_error_computation=True,
                    runtime_path=str(runtime_path), runtime_files=runtime_files, gates=gates,
                    archive_comparison=comparison, archive_receipt_sha256=archive_sha,
                    archive_identity_alias=aliases, elapsed_diagnostic_seconds=time.monotonic() - started,
                    diagnostic_prefix_ms=prefix.diagnostic_prefix_ms,
                    diagnostic_feature_ms=prefix.diagnostic_feature_ms,
                    diagnostic_feature_transfer_pack_ms=transfer_pack_ms, diagnostic_selector_ms=selector_ms,
                    timing_scope='Diagnostic eager synchronized prefix/features, feature host transfer/packing, and CPU selector; not deployment latency or speedup',
                    shared_selected_suffix_replays=len({d['arm_name'] for d in decisions}), **fit_identity))
                dump(folder / 'COMPLETE.json', dict(**identity, input_sha256=row['observation_sha256'],
                    files={name: sha(folder / name) for name in ('arrays.npz', 'STATE.json')}))
                progress = dict(stage='collect', phase=options.phase, split=row['split'], state=row['id'],
                    task=row['task_index'], selected=len(rows), completed=len(rows) - len(pending) + index + 1,
                    arms=len(selected), dynamic_decisions=len(decisions))
                dump(progress_file, progress)
                print('PROGRESS', json.dumps(progress), flush=True)
                del args, capture, keyword_args, prefix, selector_input
            except BaseException as error:
                dump(folder / 'FAILURE.json', dict(error_type=type(error).__name__, error=str(error),
                    input=row, runtime_path=str(runtime_path), **identity))
                raise
    dump(progress_file, dict(stage='complete', selected=len(rows), completed=len(rows), **identity))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', '--phase', dest='phase', required=True,
                        choices=('development', 'test_unseen'))
    parser.add_argument('--fit-dir', type=Path)
    parser.add_argument('--cohort', type=Path, default=ROOT / 'COHORT.json')
    parser.add_argument('--schedules', type=Path, default=ROOT / 'SCHEDULES.json')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'MANIFEST.json')
    parser.add_argument('--baseline-schedules', type=Path, default=BASELINE_FILE)
    parser.add_argument('--output', type=Path, default=ROOT / 'collected')
    parser.add_argument('--state-ids', nargs='+', type=int)
    parser.add_argument('--limit', type=int)

    def terminated(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise RuntimeError(f'Collector terminated by signal {signum}')

    signal.signal(signal.SIGTERM, terminated)
    main(parser.parse_args())
