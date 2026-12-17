"""Observe one native action step and pair it with pinned video-only maps.

Labels and completed action suffixes are never used in the collector. The
second identical step is an offline hook-equivalence check, not a proposed
online cost. The candidate reads from the first 30 blocks shared by ACS arms.
"""
import inspect
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from rescue_common import ROOT, read, write, sha
from legacy_features import load_inputs, Capture
from legacy_runtime import adapt_infer
from model_io import load_model
from video_policy import PromptCache
from action_probe import ActionReadCapture, run_first_action_step


def cpu_array(value):
    value = value.detach()
    if value.dtype == torch.bfloat16:
        value = value.float()
    return value.cpu().numpy().copy()


def save(path, values):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **values)
    tmp.replace(path)


def verify_files(record):
    for path, digest in record['files'].items():
        assert sha(path) == digest, ('Frozen input/source changed', path)


@torch.inference_mode()
def main():
    verify_files(read(ROOT / 'MANIFEST.json'))
    video_inputs = read(ROOT / 'VIDEO_INPUTS.json')
    verify_files(video_inputs)
    verify_files(read(ROOT / 'SNAPSHOT.json'))
    out = ROOT / 'features'
    out.mkdir(exist_ok=True)
    rows = read(ROOT / 'STATES.json')['rows']
    model, meta = load_model(out)
    model.encode_prompt = PromptCache(model.encode_prompt)
    capture = Capture()
    infer = adapt_infer(model, capture)
    modules = {}
    for obj in (model, model.mot, model.video_expert, model.action_expert):
        path = Path(inspect.getfile(type(obj))).resolve()
        modules[str(path)] = sha(path)
    write(out / 'RUNTIME.json', dict(**meta, runtime_source_modules=modules,
          scope='One native action step (30 shared fresh blocks); no continuation or simulator',
          video_inputs_sha256=sha(ROOT / 'VIDEO_INPUTS.json')))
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

    model.mot._apply_expert_post_block_tensor = counted
    receipts = {}
    started = time.monotonic()
    try:
        for index, row in enumerate(rows):
            folder = out / row['state_id']
            folder.mkdir(exist_ok=True)
            counts.update(video=0, action=0)
            kwargs, _, _, _ = load_inputs(row['current'])
            infer(**kwargs)
            args = capture.args
            assert counts == dict(video=30, action=0)
            assert args[3][0].shape[1] == 120
            assert tuple(kwargs['input_image'].shape[-2:]) == (384, 320)
            assert int(model.vae.upsampling_factor) == 16
            assert tuple(model.video_expert.patch_size) == (1, 2, 2)
            watched = (*args[:3], *args[3], *args[4], *args[5:])
            before = tuple(t.clone() for t in watched)
            torch.cuda.synchronize()
            begin = time.perf_counter()
            baseline = run_first_action_step(model, args)
            torch.cuda.synchronize()
            baseline_ms = (time.perf_counter() - begin) * 1000
            assert counts['action'] == 30
            torch.cuda.synchronize()
            begin = time.perf_counter()
            with ActionReadCapture(model) as action_capture:
                observed = run_first_action_step(model, args)
            torch.cuda.synchronize()
            capture_ms = (time.perf_counter() - begin) * 1000
            assert counts['action'] == 60
            assert torch.equal(baseline, observed), 'Observation hook changed native prediction'
            assert all(torch.equal(a, b) for a, b in zip(watched, before)), 'Native inputs changed'
            torch.cuda.synchronize()
            begin = time.perf_counter()
            result = action_capture.readout()
            torch.cuda.synchronize()
            readout_ms = (time.perf_counter() - begin) * 1000
            features, metadata = result['features'], result['metadata']
            features['action_world_weight_patch'] = features['world_weights']
            features['action_world_mass'] = features['world_mass'].mean(dim=(1, 2))
            metadata['num_tokens'] = 120
            metadata['grid'] = [12, 10]
            metadata['camera_token_counts'] = [80, 20, 20]
            metadata['world_token_order'] = 'row major 12x10: head rows0:8, wrists rows8:12, left columns0:5/right5:10'
            metadata['output_tensor_names'] = sorted(features)
            assert all(torch.isfinite(v).all() for v in features.values())
            assert torch.allclose(features['action_world_weight_patch'].sum(-1),
                                  features['action_world_mass'], atol=2e-6, rtol=2e-5)
            assert torch.allclose(features['world_conditional_weights'].sum(-1),
                                  torch.ones(30, device=observed.device), atol=2e-6, rtol=2e-5)
            assert features['masked_world_weight_max'].max() == 0
            assert counts == dict(video=30, action=60), 'Readout ran additional blocks'
            save(folder / 'FEATURES.npz', {k: cpu_array(v) for k, v in features.items()})
            write(folder / 'METADATA.json', metadata)
            write(folder / 'COMPLETE.json', dict(state_id=row['state_id'],
                  features_sha256=sha(folder / 'FEATURES.npz'),
                  metadata_sha256=sha(folder / 'METADATA.json'),
                  source_video_features_path=str(Path(video_inputs['source_root']) / 'features' / row['state_id'] / 'FEATURES.npz'),
                  source_video_features_sha256=sha(Path(video_inputs['source_root']) / 'features' / row['state_id'] / 'FEATURES.npz'),
                  history_available=row['previous'] is not None,
                  native_prediction_exact=True, native_input_tensors_unchanged=True,
                  postblocks=dict(video=30, unhooked_action=30, observed_action=30, readout=0),
                  timings_ms=dict(native_first_step=baseline_ms, captured_first_step=capture_ms,
                                  attention_readout=readout_ms)))
            receipts[str(folder / 'COMPLETE.json')] = sha(folder / 'COMPLETE.json')
            write(ROOT / 'jobs/PROGRESS.json', dict(completed=index + 1, total=len(rows),
                  state=row['state_id'], elapsed_s=round(time.monotonic() - started)))
            print('VIDEO_ACTION_STATE', index + 1, len(rows), row['state_id'],
                  'native_exact', True, 'readout_ms', round(readout_ms, 3), flush=True)
            del watched, before, args, baseline, observed, action_capture, features, result
    finally:
        model.mot._apply_expert_post_block_tensor = native_post
    write(out / 'COMPLETE.json', dict(states=len(rows), receipts=receipts,
          labels_used_by_collector=False, input_selection_was_outcome_informed=True,
          action_denoise_blocks=60 * len(rows), candidate_prefix_blocks=30,
          additional_candidate_fresh_blocks=0, simulator_rollouts=0))


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        write(ROOT / 'jobs/FAILURE.json', dict(error=repr(error), traceback=traceback.format_exc()))
        raise
