"""Measure late refresh signals before diagnostic full suffixes are executed."""
import inspect
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from rescue_common import ROOT, read, write, sha
from legacy_features import load_inputs, Capture
from model_io import load_model
from legacy_runtime import adapt_infer
from validation_runtime import ValidationSegments
from video_policy import PromptCache
from late_probe import LateProbe


def cpu_array(value):
    value = value.detach()
    if value.dtype == torch.bfloat16:
        value = value.float()
    return value.cpu().numpy().copy()


def save(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **values)
    tmp.replace(path)


@torch.inference_mode()
def main():
    out = ROOT / 'features'
    out.mkdir(exist_ok=True)
    rows = read(ROOT / 'STATES.json')['rows']
    model, meta = load_model(out)
    model.encode_prompt = PromptCache(model.encode_prompt)
    segments = ValidationSegments(model, compiled=False)
    capture = Capture()
    infer = adapt_infer(model, capture)
    schedules = {a['calls']: a for a in read(ROOT / 'SCHEDULES.json')['arms']}
    probe = LateProbe(model, schedules=schedules)
    references = {b: segments.suffix(schedules[b]['mask']) for b in (97, 165)}
    modules = {}
    for obj in (model, model.mot, model.video_expert, model.action_expert):
        path = Path(inspect.getfile(type(obj))).resolve()
        modules[str(path)] = sha(path)
    write(out / 'RUNTIME.json', dict(**meta, late_probe=probe.metadata,
          runtime_source_modules=modules,
          scope=f'{len(rows)} fixed development states; features saved before diagnostic continuations; no simulator'))
    receipts = {}
    started = time.monotonic()
    for index, row in enumerate(rows):
        folder = out / row['state_id']
        folder.mkdir(exist_ok=True)
        kwargs, _, _, _ = load_inputs(row['current'])
        infer(**kwargs)
        args = capture.args
        native = model.mot._apply_expert_post_block_tensor
        count = [0]

        def counted(*a, **k):
            count[0] += 1
            return native(*a, **k)

        def run(fn, expected):
            before_count = count[0]
            torch.cuda.synchronize()
            begin = time.perf_counter()
            value = fn()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - begin) * 1000
            actual = count[0] - before_count
            assert actual == expected, (actual, expected)
            return value, elapsed, actual

        model.mot._apply_expert_post_block_tensor = counted
        try:
            state = segments.main_prefix(*args)
            assert count[0] == 33, count[0]
            watched = (*state[:6], *state[6], args[1], args[2], args[5], *args[3], *args[4])
            pristine = tuple(v.clone() for v in watched)
            result, probe_ms, probe_calls = run(lambda: probe(state, args), 28)
            features, metadata = result['features'], result['metadata']
            assert all(torch.is_tensor(v) and torch.isfinite(v).all() for v in features.values())
            assert metadata['actual_extra_postblock_calls'] == 28
            # Commit all features before running any completed budget candidate.
            save(folder / 'FEATURES.npz', {k: cpu_array(v) for k, v in features.items()})
            write(folder / 'METADATA.json', metadata)
            feature_digest = sha(folder / 'FEATURES.npz')
            low_state = result['low_state']
            low_watched = (low_state[0], *low_state[1])
            low_pristine = tuple(v.clone() for v in low_watched)
            low_final, low_ms, low_calls = run(lambda: probe.continue_low(low_state, args), 36)
            high_final, high_ms, high_calls = run(lambda: probe.restore_high(state, args), 132)
            low_ref, low_ref_ms, low_ref_calls = run(lambda: references[97](state[:7], *args[1:]), 64)
            high_ref, high_ref_ms, high_ref_calls = run(lambda: references[165](state[:7], *args[1:]), 132)
            assert all(torch.equal(x, y) for x, y in zip(watched, pristine)), 'Common33 or world inputs mutated'
            assert all(torch.equal(x, y) for x, y in zip(low_watched, low_pristine)), 'Low61 continuation state mutated'
            low_max_abs = float((low_final.float() - low_ref.float()).abs().max())
            high_max_abs = float((high_final.float() - high_ref.float()).abs().max())
            assert torch.equal(low_final, low_ref), ('Low continuation drift', row['state_id'], low_max_abs)
            assert torch.equal(high_final, high_ref), ('High restoration drift', row['state_id'], high_max_abs)
            assert count[0] == 425, count[0]
            assert sha(folder / 'FEATURES.npz') == feature_digest
        finally:
            model.mot._apply_expert_post_block_tensor = native
        save(folder / 'DIAGNOSTICS.npz', {
            'low_final': cpu_array(low_final), 'high_final': cpu_array(high_final),
            'reference_low': cpu_array(low_ref), 'reference_high': cpu_array(high_ref)})
        write(folder / 'COMPLETE.json', dict(state_id=row['state_id'],
              features_sha256=feature_digest, metadata_sha256=sha(folder / 'METADATA.json'),
              diagnostics_sha256=sha(folder / 'DIAGNOSTICS.npz'),
              actual_common_prefix_calls=33, actual_probe_calls=probe_calls,
              actual_low_continuation_calls=low_calls, actual_high_restore_calls=high_calls,
              actual_reference_low_calls=low_ref_calls, actual_reference_high_calls=high_ref_calls,
              actual_total_calls=count[0], low_continuation_exact=True, high_restore_exact=True,
              low_max_abs=low_max_abs, high_max_abs=high_max_abs, input_unchanged=True,
              features_committed_before_full_suffixes=True, no_simulator=True,
              timings_ms=dict(probe=probe_ms, low_continuation=low_ms, high_restore=high_ms,
                              reference_low=low_ref_ms, reference_high=high_ref_ms)))
        receipts[str(folder / 'COMPLETE.json')] = sha(folder / 'COMPLETE.json')
        write(ROOT / 'jobs/PROGRESS.json', dict(completed=index + 1, total=len(rows),
              state=row['state_id'], elapsed_s=round(time.monotonic() - started)))
        print('LATE61_STATE', index + 1, len(rows), row['state_id'], 'probe_calls', probe_calls,
              'all_diagnostic_calls', count[0], 'probe_ms', round(probe_ms, 3),
              'low_exact', True, 'high_exact', True, flush=True)
        del state, args, watched, pristine, result, features, low_state, low_watched, low_pristine
    write(out / 'COMPLETE.json', dict(states=len(rows), receipts=receipts,
          labels_used_by_collector=False, input_selection_was_outcome_informed=True,
          all_features_committed_before_full_suffixes=True,
          diagnostic_actions_are_not_features=True))


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        write(ROOT / 'jobs/FAILURE.json', dict(error=repr(error), traceback=traceback.format_exc()))
        raise
