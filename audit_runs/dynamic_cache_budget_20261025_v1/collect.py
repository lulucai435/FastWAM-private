"""Shared GPU sweep: paired outputs, candidate latency and causal diagnostics."""
import argparse
import gc
import random
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from common import ROOT, BUDGETS, read, dump, sha, verify
from model_io import load_model, inputs, counters
from runtime import ActionLoop, GraphLoop, adapt_infer
from video_policy import PrefillGraph, PromptCache
from features import Probe, ProbeDone, WorldTap, observation_features


@torch.inference_mode()
def run(out):
    verify()
    from dataset import build
    records = build(out/'inputs')
    model, meta = load_model(out)
    import torch._dynamo.config as dc
    dc.cache_size_limit = 128
    dc.accumulated_cache_size_limit = 512
    video = PrefillGraph(model.mot.prefill_video_cache_tensor)
    model.mot.prefill_video_cache_tensor = video
    model.encode_prompt = PromptCache(model.encode_prompt)
    schedules = read(ROOT/'SCHEDULES.json')['budgets']
    actions = np.empty((len(records),len(BUDGETS),32,14),dtype=np.float32)
    walls = np.empty((len(records),len(BUDGETS),3),dtype=np.float64)
    features, gates = [], []
    # Four compiled graphs allow randomized, paired method ordering per state.
    loops = {b:GraphLoop(ActionLoop(model,mask=None if b==0 else schedules[str(b)]['mask'],compiled=True))
             for b in BUDGETS}
    infer = adapt_infer(model, loops[0])
    warmed = set()
    for s in records:
        kw = inputs(s)
        prompt = kw['prompt']
        if prompt in warmed:
            continue
        warmed.add(prompt)
        for b in BUDGETS:
            model._audit_runner = loops[b]
            a = infer(**kw)['action'].clone()
            assert torch.isfinite(a).all()
            assert torch.equal(a, infer(**kw)['action'])
        print('WARMED',s['id'],len(warmed),flush=True)
    video.graph.allow_capture = False
    for loop in loops.values():
        loop.allow_capture = False
    before = counters()
    rng = random.Random(20261025)
    for i,s in enumerate(records):
        kw = inputs(s)
        for rep in range(3):
            order = list(BUDGETS)
            rng.shuffle(order)
            for b in order:
                j = BUDGETS.index(b)
                model._audit_runner = loops[b]
                torch.cuda.synchronize()
                start = time.perf_counter()
                action = infer(**kw)['action']
                torch.cuda.synchronize()
                walls[i,j,rep] = (time.perf_counter()-start)*1000
                a = action.float().numpy().copy()
                assert a.shape==(32,14) and np.isfinite(a).all()
                if rep==0:
                    actions[i,j] = a
                else:
                    assert np.array_equal(actions[i,j],a), ('repeat mismatch',i,b)
        if i%40==0:
            print('PAIRED_SWEEP',i,len(records),flush=True)
        if i%100==0:
            # Partial output is never mistaken for a complete cohort.
            np.savez(out/'partial.npz',actions=actions[:i+1],wall_ms=walls[:i+1])
            dump(out/'PROGRESS.json',dict(stage='paired_sweep',completed=i+1,total=len(records)))
    assert counters()==before, 'Compilation during timing'
    assert not counters().get('graph_break',{})
    np.savez(out/'sweep.npz', actions=actions,wall_ms=walls,budgets=np.asarray(BUDGETS))
    dump(out/'SWEEP_COMPLETE.json',dict(sha256=sha(out/'sweep.npz'),states=len(records)))
    # Verify compiled numerical behavior on one state per episode, outside timing.
    for s in records:
        if s['sequence_index']!=0:
            continue
        kw = inputs(s)
        for b in BUDGETS:
            model._audit_runner = ActionLoop(model,mask=None if b==0 else schedules[str(b)]['mask'])
            a = infer(**kw)['action'].float().numpy()
            d = a-actions[s['id'],BUDGETS.index(b)]
            rmse,max_abs = float(np.sqrt(np.mean(d*d))),float(np.abs(d).max())
            assert rmse<=.02 and max_abs<=.25,(s['id'],b,rmse,max_abs)
            gates.append(dict(id=s['id'],budget=b,rmse32=rmse,max_abs=max_abs))
    tap = WorldTap(video)
    model.mot.prefill_video_cache_tensor = tap
    probe = Probe(model)
    model._audit_runner = probe.run
    previous_episode, previous = None, None
    for s in records:
        if s['episode_index']!=previous_episode:
            previous,previous_episode = None,s['episode_index']
        kw = inputs(s)
        try:
            infer(**kw)
        except ProbeDone:
            pass
        else:
            raise AssertionError('Probe did not stop')
        f,previous = observation_features(kw['input_image'],kw['proprio'],tap.current,previous)
        f.update(probe.values())
        features.append(f)
        if s['id']%40==0:
            dump(out/'features_partial.json',features)
            print('CAUSAL_FEATURES',s['id'],len(records),flush=True)
    dump(out/'FEATURES.json',features)
    dump(out/'GATES.json',gates)
    meta.update(states=len(records),budgets=list(BUDGETS),sr_measured=False,
        feature_runtime='Diagnostic eager common action prefix + graph fresh video; never uses suffix/Full output',
        latency_scope='Candidate inference only; feature extraction and budget selection excluded',
        action_captures={str(b):loops[b].capture_count for b in BUDGETS},
        compiler_before=before,compiler_after_timing=before)
    dump(out/'RUNTIME.json',meta)
    files=['sweep.npz','FEATURES.json','GATES.json','RUNTIME.json','inputs/INPUTS.json','inputs/COMPLETE.json']
    dump(out/'COMPLETE.json',dict(files={f:sha(out/f) for f in files},manifest_sha256=sha(ROOT/'MANIFEST.json')))
    dump(ROOT/'RESULT.json',dict(attempt=str(out),status='collected'))
    print('COLLECTION_COMPLETE',out,flush=True)
    from analyze import main as analyze
    analyze(out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    try:
        run(args.out)
    except BaseException as e:
        dump(args.out/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()))
        raise
