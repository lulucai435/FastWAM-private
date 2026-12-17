"""Collect low-cost quality features from pinned paired-state observations.

Recorded actions retain their recorded continuation labels. Eager replayed
actions are saved separately and are NOT assigned those labels unless exact.
The split executor must always equal its native eager whole-loop references.
"""
import hashlib
import inspect
import statistics
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
import torch

from quality_common import ROOT, read, write, sha, verify, save_npz
from legacy_features import load_inputs, Capture
from legacy_runtime import adapt_infer
from model_io import load_model
from video_policy import PromptCache
from quality_probe import QualityRunner


def array(value):
    return value.detach().float().cpu().numpy().copy() if torch.is_tensor(value) else np.asarray(value).copy()


def timed(function):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = function()
    torch.cuda.synchronize()
    return result, (time.perf_counter() - start) * 1000


def source_action(row, name):
    record = row[name]
    value = np.asarray(record['action'], dtype=np.float32)
    assert value.shape == (32, 14) and np.isfinite(value).all()
    if 'action_sha256' in record:
        assert hashlib.sha256(value.tobytes()).hexdigest() == record['action_sha256']
    return value


def source_error(actual, source):
    delta = actual.astype(np.float64) - source.astype(np.float64)
    return dict(exact=bool(np.array_equal(actual, source)),
                rmse=float(np.sqrt(np.mean(delta * delta))), max_abs=float(np.abs(delta).max()))


def profile(runner, args, repetitions):
    """Action-loop wall only; no claim about a complete quality-gated policy."""
    samples = {name: [] for name in ('reference97', 'reference165', 'low_without_pool',
               'low_with_pool', 'pair_without_pool', 'pair_with_pool')}
    for repeat in range(repetitions + 1):
        # Alternate ordering to reduce systematic thermal/order bias.
        order = list(samples) if repeat % 2 == 0 else list(reversed(samples))
        for name in order:
            if name.startswith('reference'):
                _, elapsed = timed(lambda b=int(name[9:]): array(runner.references[b](*args)))
            else:
                runner.mode = 'pair' if name.startswith('pair') else 'low'
                runner.capture_features = name.endswith('with_pool')
                def run():
                    runner(*args)
                    # Include the pooled-feature transfer for the offline CPU
                    # quality-head prototype; action CPU return in every route.
                    transferred = {k: array(v) for k, v in runner.features.items()}
                    actions = {k: array(v) for k, v in runner.outputs.items()}
                    return transferred, actions
                _, elapsed = timed(run)
            if repeat:
                samples[name].append(elapsed)
    runner.mode = 'pair'; runner.capture_features = True
    return dict(scope='Eager action loop only; same precomputed video cache. Every route includes action CPU transfers; pooled routes additionally include pooled-feature CPU transfers. No quality-head forward, video prefill, simulator, or compilation.',
                samples_ms=samples, means_ms={k: statistics.mean(v) for k, v in samples.items()},
                medians_ms={k: statistics.median(v) for k, v in samples.items()},
                repetitions=repetitions,
                low_pool_overhead_ms=statistics.mean(samples['low_with_pool'])-statistics.mean(samples['low_without_pool']),
                pair_pool_overhead_ms=statistics.mean(samples['pair_with_pool'])-statistics.mean(samples['pair_without_pool']),
                fresh_calls=dict(reference97=97, reference165=165, low_without_pool=97,
                                 low_with_pool=97, pair_without_pool=232, pair_with_pool=232))


@torch.inference_mode()
def main():
    verify()
    dataset = read(ROOT / 'CASES.json')
    for path, digest in dataset.get('files', dataset.get('source_files', {})).items():
        assert sha(path) == digest, path
    rows = dataset['rows']
    settings = read(ROOT / 'PROTOCOL.json') if (ROOT / 'PROTOCOL.json').exists() else {}
    timing_states = int(settings.get('timing_state_count', 3))
    timing_repetitions = int(settings.get('timing_repetitions', 5))
    out = ROOT / 'features'; out.mkdir(exist_ok=True)
    runtime = out / 'runtime' / str(uuid.uuid4()); runtime.mkdir(parents=True)
    model, meta = load_model(runtime)
    model.encode_prompt = PromptCache(model.encode_prompt)
    capture = Capture()
    infer = adapt_infer(model, capture)
    runner = QualityRunner(model)
    modules = {}
    for obj in (model, model.mot, model.video_expert, model.action_expert):
        path = Path(inspect.getfile(type(obj))).resolve(); modules[str(path)] = sha(path)
    write(runtime / 'RUNTIME.json', dict(**meta, runtime_source_modules=modules,
        mode='Native prefill once, paired eager action rollback executor, no simulator',
        source_actions_keep_source_labels=True, replay_actions_have_no_new_rollout_labels=True,
        shared_prefix_calls=30, low_only_calls=97, low_then_high_calls=232))
    runtime_path = runtime / 'RUNTIME.json'
    video_ids = {id(x) for x in model.video_expert.blocks}
    action_ids = {id(x) for x in model.action_expert.blocks}
    counts = dict(video=0, action=0)
    original_post = model.mot._apply_expert_post_block_tensor

    def counted(*args, **kwargs):
        block = kwargs.get('block', args[0] if args else None)
        if id(block) in video_ids: counts['video'] += 1
        elif id(block) in action_ids: counts['action'] += 1
        else: raise AssertionError('Unknown expert block')
        return original_post(*args, **kwargs)

    model.mot._apply_expert_post_block_tensor = counted
    receipts = {}; started = time.monotonic()
    try:
        for index, row in enumerate(rows):
            target = out / row['state_id']; target.mkdir(exist_ok=True)
            done = target / 'COMPLETE.json'
            if done.exists():
                record = read(done)
                assert record['manifest_sha256'] == sha(ROOT / 'MANIFEST.json')
                assert sha(target / 'FEATURES.npz') == record['features_sha256']
                assert sha(target / 'METADATA.json') == record['metadata_sha256']
                receipts[str(done)] = sha(done)
                continue
            kwargs, proprio, _, _ = load_inputs(row['current'])
            counts.update(video=0, action=0)
            _, prefill_ms = timed(lambda: infer(**kwargs))
            args = capture.args
            assert counts == dict(video=30, action=0), counts
            runner.mode = 'pair'; runner.capture_features = True
            def pair():
                runner(*args)
                return ({k: array(v) for k, v in runner.features.items()},
                        {k: array(v[0]) for k, v in runner.outputs.items()})
            (features, replay), paired_ms = timed(pair)
            execution = dict(runner.last)
            assert counts == dict(video=30, action=232), counts
            exact = {}
            for budget in (97, 165):
                reference = runner.references[budget](*args)
                exact[str(budget)] = bool(torch.equal(reference, runner.outputs[budget]))
                assert exact[str(budget)], ('Paired rollback executor differs from whole eager', row['state_id'], budget)
            assert counts == dict(video=30, action=494), counts
            low, high = source_action(row, 'low'), source_action(row, 'high')
            errors = {str(b): source_error(replay[b], low if b == 97 else high) for b in (97, 165)}
            features.update(action97=low, action165=high, source_action97=low, source_action165=high,
                            replay_action97=replay[97], replay_action165=replay[165],
                            proprio=np.asarray(proprio, dtype=np.float32))
            assert all(np.isfinite(v).all() for v in features.values())
            save_npz(target / 'FEATURES.npz', features)
            profiling = profile(runner, args, timing_repetitions) if index < timing_states else None
            metadata = dict(state_id=row['state_id'], group=row['group'],
                array_shapes={k: list(v.shape) for k, v in features.items()},
                action_representation='Model normalized float32 action, before deployment denormalization',
                candidate_action_fields='action97/action165 and source_action97/source_action165 are identical recorded source actions',
                replay_action_fields='replay_action97/replay_action165 are new eager outputs; source SR labels do not automatically apply',
                hidden97_and_hidden165='Eager candidate terminal-step pre-output hidden pooled over first8/all32; proxy-only if source action not exact',
                prefix_hidden='Current-state shared-step0 terminal hidden; first8/all32 float32 mean',
                world='Native video V at zero-index layers9/19/29; camera head80/left20/right20 means, no attention recomputation',
                camera_layout='row-major12x10: head rows0:8; wrists rows8:12, left columns0:5/right5:10',
                source_action_replay=errors, native_eager_exact=exact,
                execution=execution, timings_ms=dict(native_upstream_prefill_and_capture=prefill_ms,
                    paired_execution_and_feature_action_transfer=paired_ms), profile=profiling,
                labels_used_in_model_forward=False, raw_features_shared_across_labels=True)
            write(target / 'METADATA.json', metadata)
            write(done, dict(state_id=row['state_id'], manifest_sha256=sha(ROOT / 'MANIFEST.json'),
                cases_sha256=sha(ROOT / 'CASES.json'), input_sha256=row['current']['sha256'],
                features_sha256=sha(target / 'FEATURES.npz'), metadata_sha256=sha(target / 'METADATA.json'),
                runtime_path=str(runtime_path), runtime_sha256=sha(runtime_path),
                native_eager_exact=exact, source_action_replay=errors,
                source_action_exact=all(v['exact'] for v in errors.values()),
                terminal_hidden_primary_eligible=all(v['exact'] for v in errors.values()),
                candidate_fresh_calls=232, exact_gate_additional_offline_calls=262,
                video_prefills=1, simulator_rollouts=0))
            receipts[str(done)] = sha(done)
            write(ROOT / 'jobs/PROGRESS.json', dict(completed=index+1, total=len(rows),
                state=row['state_id'], elapsed_s=round(time.monotonic()-started)))
            print('QUALITY_FEATURE_STATE', index+1, len(rows), row['state_id'], 'eager_exact', True,
                  'source_exact', [errors[str(b)]['exact'] for b in (97, 165)], flush=True)
            del args, features, replay, reference, kwargs
    finally:
        model.mot._apply_expert_post_block_tensor = original_post
    write(out / 'COMPLETE.json', dict(states=len(rows), receipts=receipts,
        manifest_sha256=sha(ROOT / 'MANIFEST.json'), simulator_rollouts=0,
        primary_candidate_actions='recorded compiled-policy source actions',
        eager_candidate_outputs_have_no_new_success_labels=True,
        pair_executor_fresh_calls=232, low_executor_fresh_calls=97))


if __name__ == '__main__':
    try: main()
    except BaseException as error:
        write(ROOT / 'jobs/FAILURE.json', dict(error=repr(error), traceback=traceback.format_exc()))
        raise
