"""Observe native Video DiT QKV and causal history, without action denoising."""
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
from video_policy import PromptCache
from video_probe import VideoCapture, VideoProbe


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


def bank_tensors(bank):
    if bank is not None:
        for key in ('q', 'k', 'v'):
            yield from bank[key]
        for key in ('mask', 'context', 'context_mask'):
            yield bank[key]


@torch.inference_mode()
def main():
    out = ROOT / 'features'
    out.mkdir(exist_ok=True)
    rows = read(ROOT / 'STATES.json')['rows']
    model, meta = load_model(out)
    model.encode_prompt = PromptCache(model.encode_prompt)
    action_capture = Capture()
    infer = adapt_infer(model, action_capture)
    probe = VideoProbe(model)
    modules = {}
    for obj in (model, model.mot, model.video_expert, model.action_expert):
        path = Path(inspect.getfile(type(obj))).resolve()
        modules[str(path)] = sha(path)
    write(out / 'RUNTIME.json', dict(**meta, video_probe=probe.metadata,
          runtime_source_modules=modules, scope='Intrinsic video prefill QKV only; no action denoising or simulator'))
    video_ids = {id(block) for block in model.video_expert.blocks}
    action_ids = {id(block) for block in model.action_expert.blocks}
    native_post = model.mot._apply_expert_post_block_tensor
    counts = {'video': 0, 'action': 0}

    def counted(*a, **k):
        block = k.get('block', a[0] if a else None)
        if id(block) in video_ids:
            counts['video'] += 1
        elif id(block) in action_ids:
            counts['action'] += 1
        else:
            raise AssertionError('Unexpected expert block')
        return native_post(*a, **k)

    def prefill(kwargs):
        before = counts['video']
        torch.cuda.synchronize()
        begin = time.perf_counter()
        with VideoCapture(model) as capture:
            infer(**kwargs)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - begin) * 1000
        bank = capture.bank
        args = action_capture.args
        exact = all(torch.equal(bank['k'][layer], args[3][layer]) and
                    torch.equal(bank['v'][layer], args[4][layer]) for layer in range(30))
        assert exact, 'Observed video K/V differs from native action cache'
        assert counts['video'] - before == 30 and counts['action'] == 0
        assert bool(bank['mask'].all()) if bank['mask'].dtype == torch.bool else bool((bank['mask'] == 0).all())
        return bank, elapsed

    model.mot._apply_expert_post_block_tensor = counted
    receipts = {}
    started = time.monotonic()
    try:
        for index, row in enumerate(rows):
            folder = out / row['state_id']
            folder.mkdir(exist_ok=True)
            counts.update(video=0, action=0)
            kwargs, _, _, _ = load_inputs(row['current'])
            previous = controlled = None
            natural_ms = controlled_ms = None
            history = row['previous'] is not None
            if history:
                old_kwargs, _, _, _ = load_inputs(row['previous'])
                assert old_kwargs['prompt'] == kwargs['prompt'], 'History belongs to another task prompt'
                previous, natural_ms = prefill(old_kwargs)
                controlled_kwargs = dict(kwargs, input_image=old_kwargs['input_image'])
                controlled, controlled_ms = prefill(controlled_kwargs)
            baseline = None
            if index == 0:
                before = counts['video']
                infer(**kwargs)
                baseline = tuple(tuple(value.clone() for value in action_capture.args[k]) for k in (3, 4))
                assert counts['video'] - before == 30 and counts['action'] == 0
            current, current_ms = prefill(kwargs)
            if history:
                assert torch.equal(current['context'], controlled['context'])
                assert torch.equal(current['context_mask'], controlled['context_mask'])
                assert torch.equal(current['mask'], controlled['mask'])
            no_op_exact = None
            identity = None
            if baseline is not None:
                no_op_exact = all(torch.equal(current[key][layer], baseline[ki][layer])
                                  for ki, key in enumerate(('k', 'v')) for layer in range(30))
                assert no_op_exact, 'Observational hook changed native prefill'
            watched = tuple(t for bank in (current, previous, controlled) for t in bank_tensors(bank))
            before_tensors = tuple(t.clone() for t in watched)
            if index == 0:
                identity = probe.identity_control(current)
                assert identity['identity_history_exact_zero'] and identity['identity_history_max_abs'] == 0
                assert identity['extra_model_blocks'] == 0
            torch.cuda.synchronize()
            begin = time.perf_counter()
            result = probe(current, previous_bank=previous, controlled_previous_bank=controlled)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - begin) * 1000
            assert all(torch.equal(a, b) for a, b in zip(watched, before_tensors)), 'Readout changed native bank'
            features, metadata = result['features'], result['metadata']
            assert metadata['history_valid'] == history
            assert metadata['controlled_history_valid'] == history
            assert all(torch.is_tensor(v) and torch.isfinite(v).all() for v in features.values())
            assert counts['action'] == 0
            expected_video = 30 + (60 if history else 0) + (30 if index == 0 else 0)
            assert counts['video'] == expected_video
            save(folder / 'FEATURES.npz', {k: cpu_array(v) for k, v in features.items()})
            write(folder / 'METADATA.json', metadata)
            write(folder / 'COMPLETE.json', dict(state_id=row['state_id'],
                  features_sha256=sha(folder / 'FEATURES.npz'), metadata_sha256=sha(folder / 'METADATA.json'),
                  history_available=history, current_kv_exact=True,
                  natural_previous_kv_exact=True if history else None,
                  controlled_previous_kv_exact=True if history else None,
                  controlled_context_exact=True if history else None,
                  zero_action_blocks=True, input_banks_unchanged=True,
                  no_op_current_kv_exact=no_op_exact, identity_control=identity,
                  video_postblocks=dict(current=30, natural_previous=30 if history else 0,
                                        controlled_previous=30 if history else 0,
                                        baseline_unhooked=30 if index == 0 else 0),
                  timings_ms=dict(current_prefill=current_ms, natural_previous_prefill=natural_ms,
                                  controlled_previous_prefill=controlled_ms, readout=elapsed)))
            receipts[str(folder / 'COMPLETE.json')] = sha(folder / 'COMPLETE.json')
            write(ROOT / 'jobs/PROGRESS.json', dict(completed=index + 1, total=len(rows),
                  state=row['state_id'], history=history, elapsed_s=round(time.monotonic() - started)))
            print('VIDEO_QKV_STATE', index + 1, len(rows), row['state_id'], 'history', history,
                  'video_blocks', counts['video'], 'action_blocks', counts['action'],
                  'readout_ms', round(elapsed, 3), flush=True)
            del current, previous, controlled, watched, before_tensors, result, features, baseline
    finally:
        model.mot._apply_expert_post_block_tensor = native_post
    write(out / 'COMPLETE.json', dict(states=len(rows), receipts=receipts,
          labels_used_by_collector=False, input_selection_was_outcome_informed=True,
          action_denoise_blocks=0, simulator_rollouts=0))


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        write(ROOT / 'jobs/FAILURE.json', dict(error=repr(error), traceback=traceback.format_exc()))
        raise
