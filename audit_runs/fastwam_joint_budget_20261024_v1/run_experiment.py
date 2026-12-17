"""One action schedule x four video periods; independent identical native references."""
import argparse
import json
import random
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from job_support import ROOT, read, dump, sha, verify
from protocol import load_schedule, csv_write
from model_io import load_model, inputs, counters
from runtime import ActionLoop, GraphLoop, adapt_infer
from video_policy import PrefillGraph, PromptCache
from experiment import errors
from joint_runtime import HoldVideo


def counts(mask):
    skipped = sum(sum(row) for row in mask) if mask else 0
    return dict(skipped_invocations=skipped, total_invocations=300,
                actual_skip_fraction=skipped/300, eligible_skip_fraction=skipped/270)


@torch.inference_mode()
def run(kind, out):
    verify(kind)
    records = read(ROOT/'INPUTS.json')
    assert len(records) == 409 and len({s['episode_index'] for s in records}) == 12
    model, meta = load_model(out)
    kwargs = {s['id']: inputs(s) for s in records}
    native = model.infer_action
    dense_video = model.mot.prefill_video_cache_tensor
    mask = None if kind == 'full' else load_schedule(ROOT/f'{kind}.json')[0]
    native_refs, target_eager, checks = {}, {}, []
    # Full native references use the same image, current proprio, prompt, and noise.
    # They are independent of candidate action masks and video cache state.
    eager_target = adapt_infer(model, ActionLoop(model, mask=mask, compiled=False))
    for s in records:
        sid = s['id']
        action = native(**kwargs[sid])['action'].clone()
        assert torch.isfinite(action).all()
        native_refs[sid] = action
        if s['sequence_index'] == 0:
            assert torch.equal(action, native(**kwargs[sid])['action'])
            target_eager[sid] = eager_target(**kwargs[sid])['action'].clone()
        if sid % 40 == 0:
            print('NATIVE_REFERENCE', kind, sid, flush=True)
    np.savez(out/'native_actions.npz', **{str(k): v.numpy() for k, v in native_refs.items()})
    graph = GraphLoop(ActionLoop(model, mask=mask, compiled=True))
    infer = adapt_infer(model, graph)
    video = PrefillGraph(dense_video)
    model.mot.prefill_video_cache_tensor = video
    prompt_cache = PromptCache(model.encode_prompt)
    model.encode_prompt = prompt_cache
    fresh_refs = {}
    # Warm all live prompt/signature combinations before timing any candidate.
    for s in records:
        sid = s['id']
        action = infer(**kwargs[sid])['action'].clone()
        assert torch.isfinite(action).all()
        fresh_refs[sid] = action
        if sid in target_eager:
            delta = errors(action, target_eager[sid])
            assert delta['rmse32'] <= .02 and delta['max_abs'] <= .25, delta
            assert torch.equal(action, infer(**kwargs[sid])['action'])
            checks.append(dict(state_id=sid, check='same_schedule_compile_vs_eager', **delta))
        if sid % 40 == 0:
            print('OPTIMIZED_REFERENCE', kind, sid, flush=True)
    # Check text-only caching independently using a real prompt already cached.
    for s in records:
        if s['sequence_index'] == 0:
            prompt = kwargs[s['id']]['prompt']
            from legacy_runtime import tensors
            uncached = prompt_cache.fn(prompt)
            cached = prompt_cache(prompt)
            assert all(torch.equal(a, b) for a, b in zip(tensors(uncached), tensors(cached)))
    graph.allow_capture = False
    video.graph.allow_capture = False
    # Deliberately change image/proprio/noise, so graph input freshness is exercised.
    changed = dict(kwargs[0], input_image=kwargs[records[-1]['id']]['input_image'],
                   proprio=kwargs[records[-1]['id']]['proprio'], initial_noise=-kwargs[0]['initial_noise'])
    actual = infer(**changed)['action']
    model.mot.prefill_video_cache_tensor = dense_video
    expected = infer(**changed)['action']
    model.mot.prefill_video_cache_tensor = video
    delta = errors(actual, expected)
    assert delta['rmse32'] <= .02 and delta['max_abs'] <= .25, delta
    checks.append(dict(state_id=-1, check='changed_live_inputs', **delta))
    # Causal cheap candidate features only. Diagnostic computation is outside timing;
    # no deployed selector or selector latency claim is made in this experiment.
    features = {}
    for s in records:
        kw = kwargs[s['id']]
        features[s['id']] = (
            torch.nn.functional.adaptive_avg_pool2d(kw['input_image'].float(), (24, 20)).cpu(),
            kw['proprio'].float().cpu())
    episode_records = {}
    for s in records:
        episode_records.setdefault(s['episode_index'], []).append(s)
    before = counters()
    rows, first, methods = [], {}, ['p1', 'p2', 'p3', 'p4']
    rng = random.Random(20261024)
    for rep in range(3):
        order = methods.copy()
        rng.shuffle(order)
        for name in order:
            policy = HoldVideo(video, int(name[1:]))
            model.mot.prefill_video_cache_tensor = policy
            for episode, seq in episode_records.items():
                policy.reset()
                for s in seq:
                    sid = s['id']
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    action = infer(**kwargs[sid])['action']
                    torch.cuda.synchronize()
                    wall_ms = (time.perf_counter()-start)*1000
                    info = policy.info
                    assert info['sequence_index'] == s['sequence_index']
                    assert torch.isfinite(action).all()
                    if info['refresh']:
                        assert torch.equal(action, fresh_refs[sid]), ('refresh differs', name, sid)
                    key = f'{name}_{sid}'
                    if rep == 0:
                        first[key] = action.numpy().copy()
                    else:
                        assert np.array_equal(first[key], action.numpy()), ('repeat/cache leak', key)
                    anchor = seq[info['last_refresh_index']]['id']
                    image, proprio = features[sid]
                    old_image, old_proprio = features[anchor]
                    rows.append(dict(method=name, action=kind, period=int(name[1:]), repeat=rep,
                        state_id=sid, task=s['task_index'], episode=episode, frame=s['frame_index'],
                        wall_ms=wall_ms, **info, **errors(action, native_refs[sid]),
                        video_delta_rmse8=errors(action, fresh_refs[sid])['rmse8'],
                        image_drift=float((image-old_image).abs().mean()),
                        proprio_drift=float((proprio-old_proprio).square().mean().sqrt())))
            csv_write(out/'rows.csv', rows)
            np.savez(out/'actions.npz', **first)
            print('METHOD_DONE', kind, rep, name, 'rows', len(rows), flush=True)
    assert counters() == before, 'Compilation during measurement'
    assert not counters().get('graph_break', {})
    assert len(rows) == 409*4*3
    # Separate event pass identifies remaining video/encoder/action cost. Its
    # instrumentation overhead never contaminates the normal wall measurements.
    from profile_video import Instrument
    coarse = []
    for name in methods:
        policy = HoldVideo(video, int(name[1:]))
        model.mot.prefill_video_cache_tensor = policy
        inst = Instrument()
        for obj, attr, label in [(model, '_encode_input_image_latents_tensor', 'image_vae_ms'),
                                (model.video_expert, 'prepare', 'video_prepare_ms'),
                                (model.mot, 'prefill_video_cache_tensor', 'video_prefill_ms'),
                                (model, '_audit_runner', 'action_ms')]:
            inst.wrap(obj, attr, label)
        try:
            for episode, seq in episode_records.items():
                policy.reset()
                for s in seq:
                    inst.clear()
                    action = infer(**kwargs[s['id']])['action']
                    torch.cuda.synchronize()
                    assert np.array_equal(first[f'{name}_{s["id"]}'], action.numpy())
                    coarse.append(dict(method=name, state_id=s['id'], episode=episode,
                                       refresh=policy.info['refresh'], **inst.values()))
        finally:
            inst.restore()
        print('COARSE_DONE', kind, name, flush=True)
    csv_write(out/'coarse.csv', coarse)
    assert counters() == before, 'Compilation during instrumentation'
    meta.update(action=kind, **counts(mask), video='Compile+Graph; held owned K/V on skipped refreshes',
        text_cache=True, sr_measured=False, states=409, episodes=12, tasks=12, repetitions=3,
        model_wall_scope='infer_action through CPU action return; includes current VAE, current explicit proprio, cache ownership copies, video refresh, action; excludes preprocessing/H2D, warmup, diagnostics',
        action_graph_captures=graph.capture_count, action_setup_seconds=graph.capture_seconds,
        video_graph_captures=video.graph.capture_count, video_setup_seconds=video.graph.capture_seconds,
        compiler_before=before, compiler_after=counters(), protocol_sha256=sha(ROOT/'PROTOCOL.json'),
        limitations=['Recorded demonstration replay, not candidate closed-loop transitions or SR',
            'Current VAE still runs when video DiT is skipped',
            'Stale K/V also encodes old implicit proprio/context; explicit action proprio is current',
            'Schedules calibrated on other episodes of these same tasks; no unseen-task claim',
            'Two fresh bootstrap calls per episode included in timing; no learned selector/predictor'])
    dump(out/'runtime_config.json', meta)
    dump(out/'gates.json', checks)
    files = ['CONFIG.yaml', 'native_actions.npz', 'actions.npz', 'rows.csv', 'coarse.csv', 'runtime_config.json', 'gates.json']
    dump(out/'COMPLETE.json', dict(files={f:sha(out/f) for f in files}, kind=kind,
         job_manifest_sha256=sha(ROOT/'jobs'/kind/'manifest.json'), rows=len(rows), sr_measured=False))
    dump(ROOT/'jobs'/kind/'RESULT.json', dict(attempt=str(out), status='complete', sr_measured=False))
    print('COMPLETE', kind, out, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--kind', choices=['full', 'global25', 'global50'], required=True)
    p.add_argument('--attempt', type=Path, required=True)
    args = p.parse_args()
    args.attempt.mkdir(parents=True, exist_ok=False)
    try:
        run(args.kind, args.attempt)
    except BaseException as e:
        dump(args.attempt/'FAILURE.json', dict(error=repr(e), traceback=traceback.format_exc()))
        raise
