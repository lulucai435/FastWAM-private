"""Sealed, resumable eager-BF16 cache-cliff counterfactual collection.

All actions are freshly executed. Historical arrays are exact reproducibility
gates, never substituted as labels. This diagnostic does not measure latency/SR.
"""
import argparse
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
BASELINE_FILE = ROOT.parent / 'budget_indicators_20261028_v1/SCHEDULES_normal.json'
BASELINE_NAMES = ('full', 'global50', 'global60')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False,
                                    allow_nan=False) + '\n')
    temporary.replace(path)


def save_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def verify_manifest(path):
    path = Path(path)
    manifest = read(path)
    assert manifest.get('files'), 'The sealed manifest must contain files'
    for name, expected in manifest['files'].items():
        file = Path(name)
        if not file.is_absolute():
            file = path.parent / file
        assert sha(file) == expected, f'Manifest mismatch: {file}'
    return sha(path)


def validate_mask(mask):
    result = np.asarray(mask)
    assert result.shape == (10, 30) and result.dtype == bool
    assert not result[0].any(), 'The first denoising step must be Full'
    assert not result[1, :3].any(), 'The shared prefix must remain intact'
    assert not result.all(axis=1).any(), 'Every denoising step needs an update'
    return result


def load_arms(path):
    arms = read(path)['arms']
    if isinstance(arms, dict):
        arms = [dict(value, name=name) for name, value in arms.items()]
    assert arms and len({arm['name'] for arm in arms}) == len(arms)
    for arm in arms:
        mask = validate_mask(arm['mask'])
        assert int(arm['calls']) == int((~mask).sum()), arm['name']
    return arms


def load_rows(path, split=None, limit=None, state_ids=None):
    content = read(path)
    rows = content['rows'] if isinstance(content, dict) else content
    if split is not None:
        rows = [row for row in rows if row['split'] == split]
    if state_ids is not None:
        rows = [row for row in rows if int(row['id']) in state_ids]
    rows = sorted(rows, key=lambda row: (row['split'], int(row['id'])))
    assert len({(row['split'], row['id']) for row in rows}) == len(rows)
    if limit is not None:
        assert limit > 0
        rows = rows[:limit]
    assert rows, 'No selected input states'
    for row in rows:
        assert row['split'] in ('train', 'validation', 'test')
        assert 'archive_dir' in row, 'Every state needs its historical archive'
        assert sha(row['file']) == row['observation_sha256'], row['file']
    return rows


def checked(folder, identity, row):
    receipt_file = folder / 'COMPLETE.json'
    if not receipt_file.exists():
        return False
    receipt = read(receipt_file)
    for key, expected in identity.items():
        assert receipt[key] == expected, f'Incompatible completed state: {folder}: {key}'
    assert receipt['input_sha256'] == row['observation_sha256']
    for name, expected in receipt['files'].items():
        assert sha(folder / name) == expected, f'Corrupt state output: {folder / name}'
    assert set(receipt['files']) == {'arrays.npz', 'STATE.json'}
    return receipt


def archive_actions(row, baseline_spec):
    folder = Path(row['archive_dir'])
    receipt = read(folder / 'COMPLETE.json')
    assert receipt['input_sha256'] == row['observation_sha256'], folder
    for name, expected in receipt['files'].items():
        assert sha(folder / name) == expected, f'Historical checksum mismatch: {folder / name}'
    state = read(folder / 'STATE.json')['input']
    for field in ('episode_index', 'frame_index', 'task_index', 'observation_sha256'):
        assert state[field] == row[field], (folder, field)
    with np.load(folder / 'arrays.npz', allow_pickle=False) as data:
        assert data['normal_actions'].shape == (len(baseline_spec['budgets']), 32, 14)
        assert data['reference'].shape == (32, 14)
        actions = np.stack([data['normal_actions'][baseline_spec['budgets'].index(b)]
                            for b in (0, 50, 60)]).copy()
        np.testing.assert_array_equal(actions[0], data['reference'])
    assert np.isfinite(actions).all()
    return actions, sha(folder / 'COMPLETE.json')


class CallCounter:
    """Count actual executed/skipped block callbacks and validate their order."""
    def __init__(self, mask):
        self.mask = np.asarray(mask, dtype=bool)
        self.visits = 0
        self.calls = 0
        self.per_step = [0] * 10

    def __call__(self, step, layer, before, after, residual, skip):
        assert (step, layer) == divmod(self.visits, 30)
        assert bool(skip) == bool(self.mask[step, layer])
        self.visits += 1
        if not skip:
            self.calls += 1
            self.per_step[step] += 1

    def finish(self):
        assert self.visits == 300
        assert self.calls == int((~self.mask).sum())
        return self.calls


class Capture:
    def __init__(self, model):
        self.model = model
        self.args = None

    def __call__(self, *args):
        from runtime import ActionLoop
        self.args = args
        loop = ActionLoop(self.model)
        try:
            return loop(*args)
        finally:
            loop.steps.clear()


def array(tensor):
    return tensor.detach().float().cpu().numpy().copy()


def run(model, args, mask):
    from runtime import ActionLoop
    counter = CallCounter(mask)
    loop = ActionLoop(model, mask=mask, observer=counter)
    original = args[0].clone()
    try:
        value = array(loop(*args))[0]
        import torch
        assert torch.equal(args[0], original), 'The runtime mutated the shared initial noise'
        assert value.shape == (32, 14) and np.isfinite(value).all()
        return value, counter.finish(), counter.per_step
    finally:
        loop.steps.clear()
        loop.observer = None


def compare_archive(fresh, old):
    result = {}
    for index, name in enumerate(BASELINE_NAMES):
        difference = fresh[index].astype(np.float64) - old[index].astype(np.float64)
        result[name] = dict(exact=bool(np.array_equal(fresh[index], old[index])),
                            max_abs=float(np.abs(difference).max()),
                            rmse=float(np.sqrt(np.mean(difference ** 2))))
    return result


def main(options):
    manifest = Path(options.manifest)
    identity = dict(manifest_sha256=verify_manifest(manifest),
                    cohort_sha256=sha(options.cohort),
                    schedules_sha256=sha(options.schedules),
                    baseline_schedules_sha256=sha(options.baseline_schedules),
                    collector_sha256=sha(__file__))
    arms = load_arms(options.schedules)
    rows = load_rows(options.cohort, options.split, options.limit,
                     None if options.state_ids is None else set(options.state_ids))
    output = Path(options.output)
    output.mkdir(parents=True, exist_ok=True)
    pending = [row for row in rows
               if not checked(output / row['split'] / f'{row["id"]:05d}', identity, row)]
    progress_file = ROOT / f'PROGRESS_{options.split or "all"}.json'
    if not pending:
        dump(progress_file, dict(stage='complete', selected=len(rows), completed=len(rows),
                                 preflight_limit=options.limit, **identity))
        print('COLLECTION_ALREADY_COMPLETE', len(rows), flush=True)
        return

    import torch
    from model_io import load_model, inputs
    from runtime import adapt_infer
    from video_policy import PromptCache
    baseline_spec = read(options.baseline_schedules)
    baseline_masks = [validate_mask(baseline_spec['masks'][baseline_spec['budgets'].index(b)]).tolist()
                      for b in (0, 50, 60)]
    assert [int((~np.asarray(m)).sum()) for m in baseline_masks] == [300, 165, 138]
    runtime_path = output / 'runtimes' / str(uuid.uuid4())
    runtime_path.mkdir(parents=True)
    with torch.inference_mode():
        model, metadata = load_model(runtime_path)
        model.encode_prompt = PromptCache(model.encode_prompt)
        dump(runtime_path / 'RUNTIME.json', dict(**metadata, **identity,
             diagnostic_only=True, deployment_latency_measured=False, sr_measured=False,
             baseline_masks_source=str(options.baseline_schedules),
             calls_measured='Actual ActionLoop observer callbacks with skip=False'))
        runtime_files = {str(runtime_path / name): sha(runtime_path / name)
                         for name in ('RUNTIME.json', 'CONFIG.yaml')}
        native_gated = set()
        for number, row in enumerate(pending):
            folder = output / row['split'] / f'{row["id"]:05d}'
            folder.mkdir(parents=True, exist_ok=True)
            started = time.time()
            try:
                old, old_receipt_sha = archive_actions(row, baseline_spec)
                keyword_args = inputs(row)
                capture = Capture(model)
                reference = array(adapt_infer(model, capture)(**keyword_args)['action'])
                assert reference.shape == (32, 14)
                args = capture.args
                gates = []
                episode_key = (row['task_index'], row['episode_index'])
                if episode_key not in native_gated:
                    native = array(model.infer_action(**keyword_args)['action'])
                    np.testing.assert_array_equal(reference, native)
                    gates.append('Captured Full equals native eager Full exactly')
                baselines, baseline_calls = [], []
                for mask in baseline_masks:
                    value, calls, _ = run(model, args, mask)
                    baselines.append(value)
                    baseline_calls.append(calls)
                baselines = np.stack(baselines)
                np.testing.assert_array_equal(baselines[0], reference)
                comparison = compare_archive(baselines, old)
                if not all(item['exact'] for item in comparison.values()):
                    dump(folder / 'ARCHIVE_MISMATCH.json', dict(input=row,
                         comparison=comparison, runtime_path=str(runtime_path), **identity))
                    raise RuntimeError('Fresh Full/G50/G60 differ from sealed history; '
                                       'stop rather than mix backends or labels')
                gates.append('Fresh Full/G50/G60 equal archived same-input actions exactly')
                actions, actual_calls, per_step_calls = [], [], []
                for arm in arms:
                    value, calls, step_calls = run(model, args, arm['mask'])
                    assert calls == int(arm['calls'])
                    for mask, expected in zip(baseline_masks, baselines):
                        if arm['mask'] == mask:
                            np.testing.assert_array_equal(value, expected)
                    actions.append(value)
                    actual_calls.append(calls)
                    per_step_calls.append(step_calls)
                actions = np.stack(actions)
                # Repeat G50 after the arm sweep to verify per-invocation cache reset.
                replay, replay_calls, _ = run(model, args, baseline_masks[1])
                np.testing.assert_array_equal(replay, baselines[1])
                assert replay_calls == 165
                gates.append('G50 replay exact after all candidate schedules')
                rmse8 = np.sqrt(np.mean((actions[:, :8].astype(np.float64) -
                                        reference[None, :8].astype(np.float64)) ** 2,
                                       axis=(1, 2)))
                save_npz(folder / 'arrays.npz', arm_names=np.asarray([a['name'] for a in arms]),
                         actions=actions, reference=reference,
                         calls=np.asarray(actual_calls, dtype=np.int64), rmse8=rmse8,
                         baseline_names=np.asarray(BASELINE_NAMES), baseline_actions=baselines,
                         baseline_calls=np.asarray(baseline_calls, dtype=np.int64))
                dump(folder / 'STATE.json', dict(input=row, arm_names=[a['name'] for a in arms],
                     actual_calls=actual_calls, per_step_calls=per_step_calls, gates=gates,
                     archive_comparison=comparison, archive_receipt_sha256=old_receipt_sha,
                     runtime_path=str(runtime_path), runtime_files=runtime_files,
                     elapsed_diagnostic_seconds=time.time()-started,
                     timing_scope='Diagnostic collection wall time, not inference latency'))
                dump(folder / 'COMPLETE.json', dict(**identity,
                     input_sha256=row['observation_sha256'],
                     files={name:sha(folder / name) for name in ('arrays.npz', 'STATE.json')}))
                native_gated.add(episode_key)
                progress = dict(stage='collect', split=row['split'], state=row['id'],
                                task=row['task_index'], selected=len(rows),
                                completed=len(rows)-len(pending)+number+1,
                                arms=len(arms), preflight_limit=options.limit,
                                elapsed_state_seconds=time.time()-started)
                dump(progress_file, progress)
                print('PROGRESS', json.dumps(progress), flush=True)
                del args, capture, keyword_args
            except Exception as error:
                dump(folder / 'FAILURE.json', dict(error_type=type(error).__name__,
                     error=str(error), input=row, runtime_path=str(runtime_path), **identity))
                raise
    dump(progress_file, dict(stage='complete', selected=len(rows), completed=len(rows),
                             preflight_limit=options.limit, **identity))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, default=ROOT / 'COHORT.json')
    parser.add_argument('--schedules', type=Path, default=ROOT / 'SCHEDULES.json')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'MANIFEST.json')
    parser.add_argument('--baseline-schedules', type=Path, default=BASELINE_FILE)
    parser.add_argument('--output', type=Path, default=ROOT / 'collected')
    parser.add_argument('--split', choices=('train', 'validation', 'test'))
    parser.add_argument('--state-ids', nargs='+', type=int)
    parser.add_argument('--limit', type=int)
    main(parser.parse_args())
