"""Collect causal state features for recorded ordinary fixed-97 candidates.

The label remains attached to the recorded source action. The newly generated
eager action is only a replay diagnostic, never a replacement training target.
No high-budget candidate, new rollout, or extra attention readout is executed.
"""
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import time
import traceback
import uuid

import numpy as np


ROOT = Path(__file__).resolve().parent
OLD_ROOT = ROOT.parent / 'action_quality_gate_20261115_v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def row_sha(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def save_npz(path, values):
    path = Path(path)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **values)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def source_action(row):
    low = row['low']
    action = np.asarray(low['action'], dtype=np.float32)
    assert action.shape == (32, 14) and np.isfinite(action).all(), row['state_id']
    assert hashlib.sha256(action.tobytes()).hexdigest() == low['action_sha256']
    assert low['budget'] == 97 and low['continuation_budget'] == 97
    assert bool(low['success']) == bool(row['low_success'])
    return action


def audit_inputs(cases_path):
    """CPU-only identity validation; never calls a model or imports torch."""
    dataset = read(cases_path)
    files = dataset.get('files', dataset.get('source_files', {}))
    for path, digest in files.items():
        assert sha(path) == digest, ('Supplement source changed', path)
    ids = set()
    for row in dataset['rows']:
        sid = row['state_id']
        assert re.fullmatch(r'[A-Za-z0-9_-]+', sid), sid
        assert sid not in ids, ('Duplicate state', sid)
        ids.add(sid)
        low = source_action(row)
        current = row['current']
        assert sha(current['path']) == current['sha256'], current['path']
        with np.load(current['path'], allow_pickle=False) as raw:
            image = raw['input_image']
            proprio = raw['proprio']
            prompt = str(raw['prompt'].item())
            assert np.isfinite(image).all() and np.isfinite(proprio).all()
            payload = hashlib.sha256(image.tobytes() + proprio.tobytes() + prompt.encode()).hexdigest()
            assert payload == current['input_sha256'], ('Input payload differs', sid)
            assert np.array_equal(np.asarray(raw['action'], dtype=np.float32), low), ('Source action differs', sid)
            assert raw['seed'].shape == ()
        assert isinstance(row['group'], str) and row['group']
    assert dataset['rows'], 'No supplementary candidates selected'
    return dataset


def verify_manifest(root, cases_path):
    path = root / 'MANIFEST.json'
    manifest = read(path)
    files = manifest['files']
    required = [Path(__file__).resolve(), cases_path.resolve(),
                OLD_ROOT / 'quality_probe.py', OLD_ROOT / 'SCHEDULES.json']
    for required_path in required:
        assert str(required_path) in files, ('Required collector input not sealed', str(required_path))
    for source, digest in files.items():
        assert sha(source) == digest, ('Sealed input changed', source)
    print('SUPPLEMENT_MANIFEST_VERIFIED', len(files), flush=True)
    return sha(path)


def validate_completed(target, row, manifest_sha, cases_sha):
    """Resume rejects changed cases, source binding, arrays, or runtime receipt."""
    done = target / 'COMPLETE.json'
    if not done.exists():
        return False
    record = read(done)
    expected = dict(state_id=row['state_id'], manifest_sha256=manifest_sha,
                    cases_sha256=cases_sha, supplement_cases_sha256=cases_sha,
                    row_sha256=row_sha(row), input_sha256=row['current']['sha256'],
                    input_payload_sha256=row['current']['input_sha256'],
                    source_action_sha256=row['low']['action_sha256'])
    for key, value in expected.items():
        assert record[key] == value, ('Resume identity differs', row['state_id'], key)
    assert sha(target / 'FEATURES.npz') == record['features_sha256']
    assert sha(target / 'METADATA.json') == record['metadata_sha256']
    assert sha(record['runtime_path']) == record['runtime_sha256']
    with np.load(target / 'FEATURES.npz', allow_pickle=False) as arrays:
        for key in ('action97', 'source_action97'):
            assert np.array_equal(arrays[key], source_action(row))
        for key in ('world', 'prefix_hidden', 'proprio', 'replay_action97'):
            assert key in arrays and np.isfinite(arrays[key]).all()
    return True


def replay_error(actual, source):
    delta = actual.astype(np.float64) - source.astype(np.float64)
    return dict(exact=bool(np.array_equal(actual, source)),
                rmse=float(np.sqrt(np.mean(delta * delta))), max_abs=float(np.abs(delta).max()))


def main(options):
    root = options.root.resolve()
    cases_path = (options.cases or root / 'SUPPLEMENT_CASES.json').resolve()
    out = (options.output or root / 'features_supplement').resolve()
    dataset = audit_inputs(cases_path)
    rows = dataset['rows']
    cases_sha = sha(cases_path)
    if options.audit_inputs:
        print('SUPPLEMENT_INPUTS_VERIFIED', len(rows), len({r['group'] for r in rows}), flush=True)
        return
    manifest_sha = verify_manifest(root, cases_path)
    receipts = {}
    todo = []
    for row in rows:
        target = out / row['state_id']
        if validate_completed(target, row, manifest_sha, cases_sha):
            receipts[str(target / 'COMPLETE.json')] = sha(target / 'COMPLETE.json')
        else:
            todo.append(row)
    if options.verify_only:
        print('SUPPLEMENT_RESUME_VERIFIED', len(receipts), 'of', len(rows), flush=True)
        return
    if not todo:
        write(out / 'COMPLETE.json', dict(states=len(rows), receipts=receipts,
              manifest_sha256=manifest_sha, cases_sha256=cases_sha,
              supplement_cases_sha256=cases_sha, simulator_rollouts=0,
              primary_candidate_actions='recorded source actions',
              eager_candidate_outputs_have_no_new_success_labels=True))
        print('SUPPLEMENT_ALREADY_COMPLETE', len(rows), flush=True)
        return

    # These imports intentionally occur only after identity and resume checks.
    import torch
    from legacy_features import load_inputs, Capture
    from legacy_runtime import adapt_infer
    from model_io import load_model
    from video_policy import PromptCache

    spec = importlib.util.spec_from_file_location('quality_v1_frozen_probe', OLD_ROOT / 'quality_probe.py')
    probe_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe_module)

    def array(value):
        return value.detach().float().cpu().numpy().copy()

    def timed(function):
        torch.cuda.synchronize()
        start = time.perf_counter()
        value = function()
        torch.cuda.synchronize()
        return value, (time.perf_counter() - start) * 1000

    out.mkdir(parents=True, exist_ok=True)
    runtime = out / 'runtime' / str(uuid.uuid4())
    runtime.mkdir(parents=True)
    started = time.monotonic()
    write(root / 'jobs/SUPPLEMENT_PROGRESS.json', dict(stage='loading_model',
          completed=len(receipts), total=len(rows), elapsed_s=0))
    model, meta = load_model(runtime)
    model.encode_prompt = PromptCache(model.encode_prompt)
    capture = Capture()
    infer = adapt_infer(model, capture)
    runner = probe_module.QualityRunner(model, schedules_path=OLD_ROOT / 'SCHEDULES.json')
    runner.mode = 'low'
    runner.capture_features = True
    modules = {}
    for obj in (model, model.mot, model.video_expert, model.action_expert):
        path = Path(inspect.getfile(type(obj))).resolve()
        modules[str(path)] = sha(path)
    runtime_path = runtime / 'RUNTIME.json'
    write(runtime_path, dict(**meta, runtime_source_modules=modules,
          mode='Native prefill once; frozen low97 eager path; no simulator',
          collector_sha256=sha(__file__), manifest_sha256=manifest_sha,
          source_actions_keep_source_labels=True,
          replay_actions_have_no_new_rollout_labels=True,
          shared_prefix_calls=30, low_only_calls=97, high_candidates_generated=0))
    runtime_sha = sha(runtime_path)
    video_ids = {id(block) for block in model.video_expert.blocks}
    action_ids = {id(block) for block in model.action_expert.blocks}
    counts = dict(video=0, action=0)
    original_post = model.mot._apply_expert_post_block_tensor

    def counted(*args, **kwargs):
        block = kwargs.get('block', args[0] if args else None)
        if id(block) in video_ids:
            counts['video'] += 1
        elif id(block) in action_ids:
            counts['action'] += 1
        else:
            raise AssertionError('Unknown expert block')
        return original_post(*args, **kwargs)

    model.mot._apply_expert_post_block_tensor = counted
    first_unfinished = True
    try:
        with torch.inference_mode():
            for row in todo:
                target = out / row['state_id']
                target.mkdir(parents=True, exist_ok=True)
                kwargs, proprio, _, recorded = load_inputs(row['current'])
                source = source_action(row)
                assert np.array_equal(recorded, source)
                counts.update(video=0, action=0)
                _, prefill_ms = timed(lambda: infer(**kwargs))
                args = capture.args
                assert counts == dict(video=30, action=0), counts

                def low_run():
                    runner(*args)
                    return ({key: array(value) for key, value in runner.features.items()},
                            array(runner.outputs[97][0]))

                (features, replay), low_ms = timed(low_run)
                assert counts == dict(video=30, action=97), counts
                native_exact = None
                if first_unfinished:
                    reference = runner.references[97](*args)
                    native_exact = bool(torch.equal(reference, runner.outputs[97]))
                    assert native_exact, ('Split low path differs from native eager', row['state_id'])
                    assert counts == dict(video=30, action=194), counts
                    del reference
                    first_unfinished = False
                error = replay_error(replay, source)
                features.update(action97=source, source_action97=source,
                                replay_action97=replay, proprio=np.asarray(proprio, dtype=np.float32))
                assert set(features) == {'world', 'prefix_hidden', 'hidden97', 'action97',
                                         'source_action97', 'replay_action97', 'proprio'}
                assert all(np.isfinite(value).all() for value in features.values())
                save_npz(target / 'FEATURES.npz', features)
                metadata = dict(state_id=row['state_id'], group=row['group'],
                    array_shapes={key: list(value.shape) for key, value in features.items()},
                    source_backend=row.get('source_backend'),
                    low_success=bool(row['low_success']),
                    action_representation='Model normalized float32 before deployment denormalization',
                    primary_candidate_action='action97/source_action97: actual recorded source candidate',
                    replay_candidate_action='replay_action97: new eager replay; no transferred rollout label',
                    hidden97='Eager terminal hidden proxy only; excluded from primary analysis regardless of replay exactness',
                    prefix_hidden='Current shared step0 final-layer hidden, first8/all32 means; full pooled dimensions retained',
                    world='Existing native V at layers9/19/29, head80/left20/right20 token means; full pooled dimensions retained',
                    source_action_replay=error, native_eager_exact=native_exact,
                    execution=dict(runner.last),
                    timings_ms=dict(native_upstream_prefill_and_capture=prefill_ms,
                                    low_execution_and_feature_action_transfer=low_ms),
                    timing_scope='Offline eager; excludes model load; not complete rollout or head latency',
                    labels_used_in_model_forward=False, raw_features_shared_across_labels=True)
                write(target / 'METADATA.json', metadata)
                done = target / 'COMPLETE.json'
                write(done, dict(state_id=row['state_id'], manifest_sha256=manifest_sha,
                    cases_sha256=cases_sha, supplement_cases_sha256=cases_sha,
                    row_sha256=row_sha(row), input_sha256=row['current']['sha256'],
                    input_payload_sha256=row['current']['input_sha256'],
                    source_action_sha256=row['low']['action_sha256'],
                    features_sha256=sha(target / 'FEATURES.npz'),
                    metadata_sha256=sha(target / 'METADATA.json'),
                    runtime_path=str(runtime_path), runtime_sha256=runtime_sha,
                    native_eager_exact=native_exact, source_action_replay=error,
                    source_action_exact=error['exact'], terminal_hidden_primary_eligible=False,
                    candidate_fresh_calls=97, exact_gate_additional_offline_calls=97 if native_exact else 0,
                    video_prefills=1, simulator_rollouts=0))
                receipts[str(done)] = sha(done)
                write(root / 'jobs/SUPPLEMENT_PROGRESS.json', dict(stage='collecting',
                    completed=len(receipts), total=len(rows), state=row['state_id'],
                    elapsed_s=round(time.monotonic()-started)))
                print('SUPPLEMENT_FEATURE_STATE', len(receipts), len(rows), row['state_id'],
                      'source_exact', error['exact'], 'source_rmse', error['rmse'], flush=True)
                del args, kwargs, features, replay, recorded
    finally:
        model.mot._apply_expert_post_block_tensor = original_post
    write(out / 'COMPLETE.json', dict(states=len(rows), receipts=receipts,
        manifest_sha256=manifest_sha, cases_sha256=cases_sha,
        supplement_cases_sha256=cases_sha, simulator_rollouts=0,
        primary_candidate_actions='recorded source actions',
        eager_candidate_outputs_have_no_new_success_labels=True,
        low_executor_fresh_calls=97, high_candidates_generated=0))
    write(root / 'jobs/SUPPLEMENT_PROGRESS.json', dict(stage='complete', completed=len(rows),
          total=len(rows), elapsed_s=round(time.monotonic()-started)))
    print('SUPPLEMENT_COLLECTION_COMPLETE', len(rows), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--cases', type=Path)
    parser.add_argument('--output', type=Path)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--audit-inputs', action='store_true', help='Only verify candidate/source bindings; no manifest or GPU needed')
    checks.add_argument('--verify-only', action='store_true', help='Only verify manifest, sources, and existing completion receipts')
    options = parser.parse_args()
    try:
        main(options)
    except BaseException as error:
        write(options.root / 'jobs/SUPPLEMENT_FAILURE.json',
              dict(error=repr(error), traceback=traceback.format_exc()))
        raise
