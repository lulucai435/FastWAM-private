"""Fixed short diagnostic: world-conditioned FM consistency of early actions."""
import inspect
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from rescue_common import ROOT, read, write, sha
from legacy_features import load_inputs, array, Capture
from model_io import load_model
from legacy_runtime import adapt_infer
from validation_runtime import ValidationSegments
from video_policy import PromptCache
from denoise_probe import DenoiseProbe

PREVIOUS = ROOT.parent / 'rescue_signal_compatibility_probe_20261113_v1'


def cpu_array(value):
    value = value.detach()
    if value.dtype == torch.bfloat16:
        value = value.float()
    return value.cpu().numpy().copy()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **data)
    tmp.replace(path)


@torch.inference_mode()
def main():
    out = ROOT / 'features'
    out.mkdir(exist_ok=True)
    rows = read(ROOT / 'STATES.json')['rows']
    sources = read(ROOT / 'SOURCE_FEATURES.json')['files']
    model, meta = load_model(out)
    model.encode_prompt = PromptCache(model.encode_prompt)
    segments = ValidationSegments(model, compiled=False)
    capture = Capture()
    infer = adapt_infer(model, capture)
    schedules = {a['calls']: a for a in read(ROOT / 'SCHEDULES.json')['arms']}
    probe = DenoiseProbe(model, schedules=schedules)
    modules = {}
    for obj in (model, model.mot, model.video_expert, model.action_expert):
        path = Path(inspect.getfile(type(obj))).resolve()
        modules[str(path)] = sha(path)
    write(out / 'RUNTIME.json', dict(**meta, denoise_probe=probe.metadata,
          runtime_source_modules=modules, scope='12 fixed development states; no full budget suffix or simulator'))
    receipts = {}
    started = time.monotonic()
    for index, row in enumerate(rows):
        assert row['previous'] is not None
        folder = out / row['state_id']
        folder.mkdir(exist_ok=True)
        current_kw, _, _, _ = load_inputs(row['current'])
        old_kw, _, _, _ = load_inputs(row['previous'])
        # Only the image is changed. Reusing old deep KV would also change proprio.
        history_kw = dict(current_kw, input_image=old_kw['input_image'])
        assert history_kw['proprio'] is current_kw['proprio']
        assert history_kw['prompt'] == current_kw['prompt']
        torch.cuda.synchronize()
        begin = time.perf_counter()
        infer(**history_kw)
        previous_args = list(capture.args)
        previous_args[3] = tuple(v.clone() for v in previous_args[3])
        previous_args[4] = tuple(v.clone() for v in previous_args[4])
        previous_args[1] = previous_args[1].clone()
        previous_args[2] = previous_args[2].clone()
        previous_args[5] = previous_args[5].clone()
        torch.cuda.synchronize()
        history_ms = (time.perf_counter() - begin) * 1000
        infer(**current_kw)
        args = capture.args
        assert all(torch.equal(args[i], previous_args[i]) for i in (1, 2, 5, 6, 7))
        assert len(args[3]) == len(previous_args[3]) == len(args[4]) == len(previous_args[4]) == 30
        native = model.mot._apply_expert_post_block_tensor
        count = [0]

        def counted(*a, **k):
            count[0] += 1
            return native(*a, **k)

        model.mot._apply_expert_post_block_tensor = counted
        try:
            state = segments.main_prefix(*args)
            assert count[0] == 33, count[0]
            watched = (state[0], state[1], *state[6], args[1], args[2], args[5],
                       *args[3], *args[4], *previous_args[3], *previous_args[4])
            before = tuple(v.clone() for v in watched)
            torch.cuda.synchronize()
            begin = time.perf_counter()
            result = probe(state, args, previous_args=previous_args)
            torch.cuda.synchronize()
            probe_ms = (time.perf_counter() - begin) * 1000
            measured_extra = count[0] - 33
            assert measured_extra == 242 == result['metadata']['actual_extra_postblock_calls']
            assert all(torch.equal(x, y) for x, y in zip(watched, before)), 'Mutated native input/cache'
        finally:
            model.mot._apply_expert_post_block_tensor = native
        features, metadata = result['features'], result['metadata']
        assert all(torch.is_tensor(v) and torch.isfinite(v).all() for v in features.values())
        save(folder / 'FEATURES.npz', {k: cpu_array(v) for k, v in features.items()})
        write(folder / 'METADATA.json', metadata)
        old = PREVIOUS / 'features' / row['state_id'] / 'FEATURES.npz'
        assert sha(old) == sources[str(old)]
        comparison = {}
        with np.load(old, allow_pickle=False) as prior:
            for budget in (97, 165):
                delta = array(features[f'baseline_clean{budget}_tokens']) - prior[f'baseline_clean{budget}_tokens']
                comparison[str(budget)] = dict(max_abs=float(np.abs(delta).max()), rmse=float(np.sqrt(np.mean(delta ** 2))))
                assert comparison[str(budget)]['max_abs'] == 0, (row['state_id'], budget, comparison)
        write(folder / 'COMPLETE.json', dict(state_id=row['state_id'],
              features_sha256=sha(folder / 'FEATURES.npz'), metadata_sha256=sha(folder / 'METADATA.json'),
              actual_common_prefix_calls=33, actual_extra_postblock_calls=measured_extra,
              probe_wall_ms=probe_ms, offline_history_prefill_ms=history_ms,
              input_unchanged=True, current_context_exact=True, previous_native_comparison=comparison,
              previous_image_source=row['previous']['path'], current_condition_source=row['current']['path'],
              no_full_budget_suffix_executed=True, no_simulator=True))
        receipts[str(folder / 'COMPLETE.json')] = sha(folder / 'COMPLETE.json')
        write(ROOT / 'jobs/PROGRESS.json', dict(completed=index + 1, total=len(rows),
              state=row['state_id'], elapsed_s=round(time.monotonic() - started)))
        print('DENOISE_STATE', index + 1, len(rows), row['state_id'], 'extra_postblocks', measured_extra,
              'probe_ms', round(probe_ms, 3), flush=True)
        del previous_args, state, args, watched, before, result, features
    write(out / 'COMPLETE.json', dict(states=len(rows), receipts=receipts,
          labels_used_by_collector=False, input_selection_was_outcome_informed=True,
          history_conditioning='Previous image re-prefilled with current proprio/prompt; contexts exact'))


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        write(ROOT / 'jobs/FAILURE.json', dict(error=repr(error), traceback=traceback.format_exc()))
        raise
