"""Collect native initial-world V vectors without action denoising or rollouts.

The unchanged native observation prefill supplies video-cache V. The replaced
action loop returns its initial latent immediately; that placeholder output is
discarded and never saved as an action, interpreted as a prediction, or executed.
Only current inputs enter the model. Labels are never used by model forward.
"""
import argparse
import inspect
from pathlib import Path
import time
import traceback
import uuid

import numpy as np
import torch

from legacy_features import Capture
from legacy_runtime import adapt_infer
from model_io import load_model
from quality_probe import world_pool
from video_policy import PromptCache
from world_io import input_arrays, read, save_npz, sha, validated_receipt, write


def cpu(value):
    return value.detach().float().cpu().numpy().copy()


def prepare(record):
    image, proprio, prompt, seed, digest = input_arrays(record)
    dtypes = record.get('dtypes', {})
    image_dtype = dtypes.get('input_image', 'torch.bfloat16').split('.')[-1]
    proprio_dtype = dtypes.get('proprio', 'torch.float32').split('.')[-1]
    assert image_dtype == 'bfloat16', image_dtype
    assert proprio_dtype in ('float32', 'bfloat16'), proprio_dtype
    kwargs = dict(prompt=prompt,
        input_image=torch.from_numpy(image).to('cuda', getattr(torch, image_dtype)),
        proprio=torch.from_numpy(proprio).to('cuda', getattr(torch, proprio_dtype)),
        seed=seed, action_horizon=32, num_inference_steps=10, sigma_shift=5.,
        rand_device='cpu', tiled=False, compile_action_infer=False)
    return kwargs, proprio.reshape(-1), digest


@torch.inference_mode()
def collect(root):
    root = Path(root).resolve()
    cases_path = root / 'CASES.json'
    manifest_path = root / 'MANIFEST.json'
    manifest = read(manifest_path)
    for path, digest in manifest['files'].items():
        assert sha(path) == digest, path
    manifest_digest, cases_digest = sha(manifest_path), sha(cases_path)
    rows = read(cases_path)['rows']
    assert rows and len({r['state_id'] for r in rows}) == len(rows)
    assert len({r['scene_key'] for r in rows}) == len(rows)
    for row in rows:
        assert row['state_id'] and all(c.isalnum() or c in '_-' for c in row['state_id'])
        assert sha(row['current']['path']) == row['current']['sha256']
    output = root / 'features'
    output.mkdir(exist_ok=True)
    receipts = {}
    prior_extra_video_blocks = 0
    pending = []
    for row in rows:
        folder = output / row['state_id']
        completed = validated_receipt(folder, row, manifest_digest, cases_digest)
        if completed is not None:
            receipts[str(folder / 'COMPLETE.json')] = sha(folder / 'COMPLETE.json')
            prior_extra_video_blocks += completed['repeat_validation_extra_video_blocks']
        else:
            pending.append(row)
    if not pending:
        completion = dict(status='complete', states=len(rows), receipts=receipts,
            manifest_sha256=manifest_digest, cases_sha256=cases_digest,
            action_denoise_blocks=0, simulator_rollouts=0, resumed_without_model_load=True,
            labels_used_by_model=False, feature_video_blocks=30 * len(rows),
            validation_extra_video_blocks=prior_extra_video_blocks,
            total_observed_video_blocks=30 * len(rows) + prior_extra_video_blocks)
        write(output / 'COMPLETE.json', completion)
        write(root / 'jobs/WORLD_COMPLETE.json', completion)
        return completion

    runtime = output / 'runtime' / str(uuid.uuid4())
    runtime.mkdir(parents=True)
    model, metadata = load_model(runtime)
    model.encode_prompt = PromptCache(model.encode_prompt)
    capture = Capture()
    infer = adapt_infer(model, capture)
    runtime_sources = {}
    for obj in (model, model.mot, model.video_expert, model.action_expert):
        file = Path(inspect.getfile(type(obj))).resolve()
        runtime_sources[str(file)] = sha(file)
    for function in (world_pool, adapt_infer, Capture):
        file = Path(inspect.getfile(function)).resolve()
        runtime_sources[str(file)] = sha(file)
    runtime_file = runtime / 'RUNTIME.json'
    write(runtime_file, dict(**metadata, runtime_source_modules=runtime_sources,
        collector_sha256=sha(Path(__file__)), manifest_sha256=manifest_digest,
        scope='Initial native video prefill V pooling; action loop bypassed; no simulator',
        returned_action_placeholder='Initial noise returned by Capture; discarded, never saved or executed',
        pooling='Original world_pool: zero-based layers9/19/29, head80/left20/right20 token means',
        labels_used_by_model=False, zero_action_denoise_blocks=True))

    video_ids = {id(block) for block in model.video_expert.blocks}
    action_ids = {id(block) for block in model.action_expert.blocks}
    counts = dict(video=0, action=0)
    original = model.mot._apply_expert_post_block_tensor

    def counted(*args, **kwargs):
        block = kwargs.get('block', args[0] if args else None)
        if id(block) in video_ids:
            counts['video'] += 1
        elif id(block) in action_ids:
            counts['action'] += 1
        else:
            raise AssertionError('Unexpected expert block in native prefill')
        return original(*args, **kwargs)

    def one_prefill(kwargs):
        counts.update(video=0, action=0)
        torch.cuda.synchronize()
        started = time.perf_counter()
        infer(**kwargs)  # The placeholder action result is intentionally ignored.
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000
        assert counts == dict(video=30, action=0), counts
        args = capture.args
        assert len(args[4]) == 30
        return args, elapsed

    model.mot._apply_expert_post_block_tensor = counted
    started_all = time.monotonic()
    try:
        for index, row in enumerate(pending):
            folder = output / row['state_id']
            folder.mkdir(exist_ok=True)
            kwargs, proprio, input_digest = prepare(row['current'])
            args, prefill_ms = one_prefill(kwargs)
            values = args[4]
            # Float means must be observational. Check a representative exact
            # full bank on the first newly collected scene in each process.
            watched = [v.clone() for v in values] if index == 0 else None
            torch.cuda.synchronize()
            started_pool = time.perf_counter()
            pooled = world_pool(values)
            world = cpu(pooled)
            torch.cuda.synchronize()
            pooling_ms = (time.perf_counter() - started_pool) * 1000
            assert world.shape == (3, 3, 3072) and np.isfinite(world).all()
            unchanged = None
            repeated_exact = None
            repeat_ms = 0.
            if watched is not None:
                unchanged = all(torch.equal(a, b) for a, b in zip(values, watched))
                assert unchanged, 'world_pool modified a native V tensor'
                del watched
                saved_world = pooled.clone()
                repeat_args, repeat_ms = one_prefill(kwargs)
                repeated_exact = bool(torch.equal(saved_world, world_pool(repeat_args[4])))
                assert repeated_exact, 'Repeated native initial-world representation differs'
                del repeat_args, saved_world
            assert counts['action'] == 0
            save_npz(folder / 'FEATURES.npz', dict(world=world, proprio=proprio.astype(np.float32)))
            info = dict(state_id=row['state_id'], task=row['task'], scene_key=row['scene_key'],
                current_input=row['current'], input_sha256=input_digest,
                feature_boundary='Current observation prefill, before any action block or budget-dependent suffix',
                world_shape=[3, 3, 3072], world_layers0=[9, 19, 29],
                camera_order=['head', 'left_wrist', 'right_wrist'],
                camera_grid='12x10 row-major; head rows0:8, wrists rows8:12 with5 columns each',
                proprio_shape=[14], labels_used_by_model=False,
                future_or_completed_action_features=False, video_blocks=30, action_blocks=0,
                repeat_validation_extra_video_blocks=30 if index == 0 else 0,
                pooling_preserved_values_exact=unchanged, repeat_world_exact=repeated_exact,
                timings_ms=dict(native_prefill=prefill_ms, pooling_and_cpu_transfer=pooling_ms,
                                repeat_prefill_validation=repeat_ms),
                timing_scope='Offline eager prefill and pooling; excludes simulator reset, preprocessing and model loading; not deployed latency')
            write(folder / 'METADATA.json', info)
            receipt = dict(state_id=row['state_id'], scene_key=row['scene_key'],
                manifest_sha256=manifest_digest, cases_sha256=cases_digest,
                input_file_sha256=row['current']['sha256'], input_sha256=input_digest,
                features_sha256=sha(folder / 'FEATURES.npz'), metadata_sha256=sha(folder / 'METADATA.json'),
                runtime_path=str(runtime_file), runtime_sha256=sha(runtime_file),
                video_blocks=30, action_blocks=0, zero_action_blocks=True,
                simulator_rollouts=0, repeat_validation_extra_video_blocks=30 if index == 0 else 0,
                repeat_world_exact=repeated_exact)
            write(folder / 'COMPLETE.json', receipt)
            receipts[str(folder / 'COMPLETE.json')] = sha(folder / 'COMPLETE.json')
            write(root / 'jobs/WORLD_PROGRESS.json', dict(completed=len(receipts), total=len(rows),
                state_id=row['state_id'], task=row['task'], elapsed_s=round(time.monotonic()-started_all),
                zero_action_blocks=True))
            print('INITIAL_WORLD_COMPLETE', len(receipts), '/', len(rows), row['state_id'],
                  'video_blocks', 30, 'action_blocks', 0, flush=True)
            del kwargs, args, values, pooled, world
            capture.args = None
    finally:
        model.mot._apply_expert_post_block_tensor = original

    assert len(receipts) == len(rows)
    completion = dict(status='complete', states=len(rows), receipts=receipts,
        manifest_sha256=manifest_digest, cases_sha256=cases_digest,
        action_denoise_blocks=0, simulator_rollouts=0, labels_used_by_model=False,
        one_native_video_prefill_per_state=True, feature_video_blocks=30 * len(rows),
        validation_extra_video_blocks=prior_extra_video_blocks + 30,
        total_observed_video_blocks=30 * len(rows) + prior_extra_video_blocks + 30)
    write(output / 'COMPLETE.json', completion)
    write(root / 'jobs/WORLD_COMPLETE.json', completion)
    return completion


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    try:
        collect(args.root)
    except BaseException as error:
        write(args.root / 'jobs/WORLD_FAILURE.json', dict(error=repr(error), traceback=traceback.format_exc()))
        raise
