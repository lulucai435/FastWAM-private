"""Frozen-input allocation screening with native and historical action gates.

This collector measures actions and actual layer execution counts. Its elapsed
time is diagnostic wall time; it is not compiled deployment latency or SR.
"""
import argparse
import importlib.util
import os
from pathlib import Path
import re
import signal
import time
import uuid

import numpy as np


ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'
PRIOR_COLLECTOR = ROOT.parent / 'cache_cliff_20261029_v1/collect.py'
spec = importlib.util.spec_from_file_location('_frozen_cliff_collect', PRIOR_COLLECTOR)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
read, sha, dump, save_npz = prior.read, prior.sha, prior.dump, prior.save_npz
validate_mask, CallCounter, Capture, array = prior.validate_mask, prior.CallCounter, prior.Capture, prior.array
BASELINE_FILE, BASELINE_NAMES = prior.BASELINE_FILE, prior.BASELINE_NAMES
CACHE_DTYPES = ('bfloat16', 'float32_delta')


def verify_manifest(path):
    """Verify a merged or explicitly dependency-linked seal without double I/O."""
    path = Path(path).resolve()
    pins, visited = {}, set()

    def visit(manifest_path):
        manifest_path = Path(manifest_path).resolve()
        if manifest_path in visited:
            return
        visited.add(manifest_path)
        manifest = read(manifest_path)
        assert manifest.get('files'), manifest_path
        for filename, expected in manifest['files'].items():
            file = Path(filename)
            file = (file if file.is_absolute() else manifest_path.parent / file).resolve()
            assert file not in pins or pins[file] == expected, file
            pins[file] = expected
        for dependency in manifest.get('dependency_manifests', []):
            dependency = Path(dependency)
            visit(dependency if dependency.is_absolute() else manifest_path.parent / dependency)

    visit(path)
    for filename, expected in pins.items():
        assert sha(filename) == expected, f'Manifest mismatch: {filename}'
    for filename in (Path(__file__).resolve(), ROOT / 'runtime_controls.py', PRIOR_COLLECTOR):
        assert filename in pins, f'Executable dependency missing from seal: {filename}'
    print('MANIFEST_VERIFIED', len(pins), flush=True)
    return sha(path)


def load_arms(path):
    arms = read(path)['arms']
    if isinstance(arms, dict):
        arms = [dict(value, name=name) for name, value in arms.items()]
    assert arms and len({arm['name'] for arm in arms}) == len(arms)
    for arm in arms:
        assert re.fullmatch(r'[A-Za-z0-9_-]+', arm['name'])
        mask = validate_mask(arm['mask'])
        assert int(arm['calls']) == int((~mask).sum()), arm['name']
        arm.setdefault('cache_dtype', 'bfloat16')
        assert arm['cache_dtype'] in CACHE_DTYPES, arm['cache_dtype']
    return arms


def load_rows(path, split=None, limit=None, state_ids=None):
    content = read(path)
    rows = content['rows'] if isinstance(content, dict) else content
    if split is not None:
        rows = [row for row in rows if row['split'] == split]
    if state_ids is not None:
        rows = [row for row in rows if int(row['id']) in state_ids]
    # Reproduction gates execute before unseen screening observations.
    rows = sorted(rows, key=lambda row: (row.get('evaluation_role') != 'reproduction_gate',
                                        row['split'], int(row['id'])))
    assert len({(row['split'], int(row['id'])) for row in rows}) == len(rows)
    if limit is not None:
        assert limit > 0
        rows = rows[:limit]
    assert rows, 'No selected states'
    for row in rows:
        assert isinstance(row['split'], str) and re.fullmatch(r'[A-Za-z0-9_-]+', row['split'])
        assert int(row['id']) >= 0
        for field in ('task_index', 'episode_index', 'frame_index'):
            assert field in row, field
        assert row.get('evaluation_role', 'screen') in ('screen', 'reproduction_gate')
        if row.get('evaluation_role') == 'reproduction_gate':
            assert row.get('archive_dir'), 'Reproduction gate needs historical actions'
        assert sha(row['file']) == row['observation_sha256'], row['file']
    return rows


def select_arms(arms, row):
    names = row.get('arm_names')
    if names is None:
        return arms
    assert names and len(set(names)) == len(names)
    lookup = {arm['name']: arm for arm in arms}
    assert set(names).issubset(lookup), names
    return [lookup[name] for name in names]


def checked(folder, identity, row):
    receipt = prior.checked(folder, identity, row)
    if not receipt:
        return False
    state = read(folder / 'STATE.json')
    assert state['input'] == row, 'Input metadata changed after seal'
    for filename, expected in state['runtime_files'].items():
        assert sha(filename) == expected, filename
    return receipt


def run(model, args, mask, cache_dtype='bfloat16'):
    from runtime import ActionLoop
    from runtime_controls import Float32DeltaActionLoop
    import torch
    assert cache_dtype in CACHE_DTYPES
    counter = CallCounter(mask)
    cls = ActionLoop if cache_dtype == 'bfloat16' else Float32DeltaActionLoop
    loop = cls(model, mask=mask, observer=counter)
    original = args[0].clone()
    try:
        value = array(loop(*args))[0]
        assert torch.equal(args[0], original), 'Shared initial noise was mutated'
        assert value.shape == (32, 14) and np.isfinite(value).all()
        return value, counter.finish(), counter.per_step
    finally:
        loop.steps.clear()
        loop.observer = None


def error_metrics(actions, reference):
    delta = actions.astype(np.float64) - reference[None].astype(np.float64)
    assert delta.ndim == 3 and delta.shape[1:] == (32, 14) and np.isfinite(delta).all()
    return dict(rmse8=np.sqrt(np.mean(delta[:, :8] ** 2, axis=(1, 2))),
                rmse32=np.sqrt(np.mean(delta ** 2, axis=(1, 2))),
                max_abs8=np.max(np.abs(delta[:, :8]), axis=(1, 2)),
                max_abs32=np.max(np.abs(delta), axis=(1, 2)))


def main(options):
    identity = dict(manifest_sha256=verify_manifest(options.manifest),
        cohort_sha256=sha(options.cohort), schedules_sha256=sha(options.schedules),
        baseline_schedules_sha256=sha(options.baseline_schedules),
        collector_sha256=sha(__file__), runtime_controls_sha256=sha(ROOT / 'runtime_controls.py'),
        prior_collector_sha256=sha(PRIOR_COLLECTOR))
    arms = load_arms(options.schedules)
    rows = load_rows(options.cohort, options.split, options.limit,
                     None if options.state_ids is None else set(options.state_ids))
    for row in rows:
        select_arms(arms, row)
    output = Path(options.output)
    output.mkdir(parents=True, exist_ok=True)
    pending = [row for row in rows if not checked(output / row['split'] / f'{int(row["id"]):05d}', identity, row)]
    progress_file = ROOT / f'PROGRESS_{options.split or "all"}.json'
    if not pending:
        dump(progress_file, dict(stage='complete', selected=len(rows), completed=len(rows), **identity))
        print('COLLECTION_ALREADY_COMPLETE', len(rows), flush=True)
        return

    import torch
    import model_io
    import runtime
    import protocol
    from video_policy import PromptCache
    for module in (model_io, runtime, protocol):
        assert Path(module.__file__).resolve() == BASE / f'{module.__name__}.py', module.__file__
    baseline_spec = read(options.baseline_schedules)
    baseline_masks = [validate_mask(baseline_spec['masks'][baseline_spec['budgets'].index(b)]).tolist()
                      for b in (0, 50, 60)]
    assert [int((~np.asarray(m)).sum()) for m in baseline_masks] == [300, 165, 138]
    runtime_path = output / 'runtimes' / str(uuid.uuid4())
    runtime_path.mkdir(parents=True)
    with torch.inference_mode():
        model, metadata = model_io.load_model(runtime_path)
        model.encode_prompt = PromptCache(model.encode_prompt)
        dump(runtime_path / 'RUNTIME.json', dict(**metadata, **identity,
            diagnostic_only=True, deployment_latency_measured=False, sr_measured=False,
            fp32_control='Only cache delta subtraction/storage and reused-position addition are FP32; fresh BF16 outputs stay untouched',
            calls_measured='Actual ActionLoop observer callbacks with skip=False'))
        runtime_files = {str(runtime_path / name): sha(runtime_path / name) for name in ('RUNTIME.json', 'CONFIG.yaml')}
        for number, row in enumerate(pending):
            folder = output / row['split'] / f'{int(row["id"]):05d}'
            folder.mkdir(parents=True, exist_ok=True)
            started = time.monotonic()
            try:
                selected = select_arms(arms, row)
                keyword_args = model_io.inputs(row)
                capture = Capture(model)
                reference = array(runtime.adapt_infer(model, capture)(**keyword_args)['action'])
                assert reference.shape == (32, 14) and np.isfinite(reference).all()
                args = capture.args
                native = array(model.infer_action(**keyword_args)['action'])
                np.testing.assert_array_equal(reference, native)
                gates = ['Captured Full equals native eager Full exactly']
                baselines, baseline_calls = [], []
                for mask in baseline_masks:
                    value, calls, _ = run(model, args, mask)
                    baselines.append(value)
                    baseline_calls.append(calls)
                baselines = np.stack(baselines)
                np.testing.assert_array_equal(baselines[0], reference)
                fp32_full, fp32_full_calls, _ = run(model, args, baseline_masks[0], 'float32_delta')
                assert fp32_full_calls == 300
                np.testing.assert_array_equal(fp32_full, reference)
                gates.append('FP32-delta all-fresh loop equals native Full exactly')
                comparison, old_receipt_sha = None, None
                if row.get('archive_dir'):
                    old, old_receipt_sha = prior.archive_actions(row, baseline_spec)
                    comparison = prior.compare_archive(baselines, old)
                    if not all(item['exact'] for item in comparison.values()):
                        dump(folder / 'ARCHIVE_MISMATCH.json', dict(input=row, comparison=comparison, **identity))
                        raise RuntimeError('Fresh Full/G50/G60 differ from archived same-input actions')
                    gates.append('Fresh Full/G50/G60 equal historical same-input actions exactly')
                actions, actual_calls, step_calls = [], [], []
                for arm in selected:
                    value, calls, per_step = run(model, args, arm['mask'], arm['cache_dtype'])
                    assert calls == int(arm['calls'])
                    if arm['cache_dtype'] == 'bfloat16':
                        for mask, expected in zip(baseline_masks, baselines):
                            if arm['mask'] == mask:
                                np.testing.assert_array_equal(value, expected)
                    actions.append(value)
                    actual_calls.append(calls)
                    step_calls.append(per_step)
                actions = np.stack(actions)
                replay, calls, _ = run(model, args, baseline_masks[1])
                assert calls == 165
                np.testing.assert_array_equal(replay, baselines[1])
                gates.append('BF16 G50 replay exact after candidate and precision sweep')
                save_npz(folder / 'arrays.npz', arm_names=np.asarray([a['name'] for a in selected]),
                    cache_dtypes=np.asarray([a['cache_dtype'] for a in selected]),
                    actions=actions, reference=reference, calls=np.asarray(actual_calls, dtype=np.int64),
                    per_step_calls=np.asarray(step_calls, dtype=np.int64), **error_metrics(actions, reference),
                    baseline_names=np.asarray(BASELINE_NAMES), baseline_actions=baselines,
                    baseline_calls=np.asarray(baseline_calls, dtype=np.int64))
                dump(folder / 'STATE.json', dict(input=row, arm_names=[a['name'] for a in selected],
                    cache_dtypes=[a['cache_dtype'] for a in selected], actual_calls=actual_calls,
                    per_step_calls=step_calls, gates=gates, archive_comparison=comparison,
                    archive_receipt_sha256=old_receipt_sha, runtime_path=str(runtime_path),
                    runtime_files=runtime_files, elapsed_diagnostic_seconds=time.monotonic() - started,
                    timing_scope='Diagnostic wall time, not deployment latency'))
                dump(folder / 'COMPLETE.json', dict(**identity, input_sha256=row['observation_sha256'],
                    files={name: sha(folder / name) for name in ('arrays.npz', 'STATE.json')}))
                progress = dict(stage='collect', split=row['split'], state=row['id'], task=row['task_index'],
                    evaluation_role=row.get('evaluation_role', 'screen'), selected=len(rows),
                    completed=len(rows) - len(pending) + number + 1, arms=len(selected),
                    elapsed_state_seconds=time.monotonic() - started)
                dump(progress_file, progress)
                print('PROGRESS', __import__('json').dumps(progress), flush=True)
                del args, capture, keyword_args
            except BaseException as error:
                dump(folder / 'FAILURE.json', dict(error_type=type(error).__name__, error=str(error),
                    input=row, runtime_path=str(runtime_path), **identity))
                raise
    dump(progress_file, dict(stage='complete', selected=len(rows), completed=len(rows), **identity))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, default=ROOT / 'COHORT.json')
    parser.add_argument('--schedules', type=Path, default=ROOT / 'SCHEDULES.json')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'MANIFEST.json')
    parser.add_argument('--baseline-schedules', type=Path, default=BASELINE_FILE)
    parser.add_argument('--output', type=Path, default=ROOT / 'collected')
    parser.add_argument('--split')
    parser.add_argument('--state-ids', nargs='+', type=int)
    parser.add_argument('--limit', type=int)

    def terminated(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise RuntimeError(f'Collector terminated by signal {signum}')

    signal.signal(signal.SIGTERM, terminated)
    main(parser.parse_args())
