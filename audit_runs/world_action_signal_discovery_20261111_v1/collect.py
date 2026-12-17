"""Replay400 existing development inputs; collect causal signals, then suffix labels."""
import hashlib
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from signal_common import ROOT, PARENT, masks, read, write, sha, verify
from model_io import load_model
from legacy_runtime import GraphLoop, adapt_infer
from validation_runtime import ValidationSegments
from video_policy import PrefillGraph, PromptCache
from signal_runtime import SignalProbe


def array(x): return x.detach().float().cpu().numpy().copy()


def save_npz(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream: np.savez_compressed(stream, **values)
    tmp.replace(path)


class Capture:
    def __call__(self, *args): self.args = args; return args[0]


def inputs(row):
    meta = read(row['feature_file'])
    assert sha(row['input_file']) == meta['inputs_sha256']
    with np.load(row['input_file'], allow_pickle=False) as data:
        kw = dict(prompt=str(data['prompt'].item()),
                  input_image=torch.from_numpy(data['input_image'].copy()).to('cuda', getattr(torch, meta['input_dtypes']['input_image'].split('.')[-1])),
                  proprio=torch.from_numpy(data['proprio'].copy()).to('cuda', getattr(torch, meta['input_dtypes']['proprio'].split('.')[-1])),
                  initial_noise=torch.from_numpy(data['initial_noise'].copy()), seed=None,
                  action_horizon=32, num_inference_steps=10, sigma_shift=5., rand_device='cpu', tiled=False, compile_action_infer=False)
    return kw


@torch.inference_mode()
def main():
    verify(); out = ROOT / 'collection'; out.mkdir(exist_ok=True)
    cohort = read(ROOT / 'COHORT.json')['rows']; completed_episodes=set(); receipts={}
    for episode in sorted({r['episode'] for r in cohort}):
        group=[r for r in cohort if r['episode']==episode]
        paths=[out/r['task']/f"{r['scene_id']:04d}"/f"{r['plan_index']:04d}"/'COMPLETE.json' for r in group]
        if not all(p.exists() for p in paths):continue
        for p in paths:
            receipt=read(p);assert receipt['manifest_sha256']==sha(ROOT/'MANIFEST.json')
            for name,digest in receipt['files'].items():assert sha(p.parent/name)==digest
            receipts[str(p)]=sha(p)
        completed_episodes.add(episode)
    if len(completed_episodes)==16:
        write(out/'COMPLETE.json',dict(states=len(cohort),source_episodes=16,receipts=receipts,manifest_sha256=sha(ROOT/'MANIFEST.json')))
        return
    model, meta = load_model(out)
    import torch._dynamo.config as config
    config.cache_size_limit = 256; config.accumulated_cache_size_limit = 1024
    model.mot.prefill_video_cache_tensor = PrefillGraph(model.mot.prefill_video_cache_tensor)
    model.encode_prompt = PromptCache(model.encode_prompt)
    write(out / 'RUNTIME.json', dict(**meta, signal_scope='Causal33prefix; no candidate suffix in current signal', deployment_timing=False))
    segments = ValidationSegments(model, compiled=True)
    prefix = GraphLoop(segments.main_prefix)
    bank = masks()
    suffix = {b: GraphLoop(segments.suffix(bank[b]['mask'])) for b in (97, 138, 165, 300)}
    capture = Capture(); infer = adapt_infer(model, capture); probe = SignalProbe(model)
    last_episode = None; started = time.monotonic()
    for index, row in enumerate(cohort):
        episode = row['episode']
        if episode in completed_episodes:continue
        if episode != last_episode: probe.reset(); last_episode = episode
        folder = out / row['task'] / f"{row['scene_id']:04d}" / f"{row['plan_index']:04d}"
        write(ROOT / 'jobs/PROGRESS.json', dict(stage='collect', completed=index, total=len(cohort), state=row['state_id'], elapsed_s=round(time.monotonic()-started)))
        kw = inputs(row); infer(**kw); args = capture.args
        state = prefix(*args)
        # Reference computed before readout only at runtime gate, never fed to it.
        gate = row['plan_index'] == 0
        before = suffix[165](state[:7], *args[1:]).clone() if gate else None
        torch.cuda.synchronize(); begin = time.perf_counter()
        signals = probe(state, args)
        torch.cuda.synchronize(); signal_ms = (time.perf_counter()-begin)*1000
        valid = signals.pop('history_valid')
        assert valid == (row['plan_index'] > 0)
        data = {k: array(v) for k, v in signals.items()}
        assert all(np.isfinite(a).all() for a in data.values())
        baseline = read(row['feature_file'])['features']
        data['baseline41'] = np.concatenate([np.asarray(baseline[n], dtype=np.float32) for n in ('input', 'prefix', 'motion')])
        save_npz(folder / 'FEATURES.npz', **data)
        write(folder / 'FEATURES_COMPLETE.json', dict(**row, features_sha256=sha(folder / 'FEATURES.npz'),
              saved_before_current_suffix_labels=True, first_state_gate_reference_excluded_from_features=gate,
              history_valid=valid, signal_eager_wall_ms=signal_ms))
        actions = {b: suffix[b](state[:7], *args[1:]).clone() for b in (97, 138, 165, 300)}
        digest = hashlib.sha256(array(actions[165][0]).tobytes()).hexdigest()
        assert digest == row['teacher_action_sha256'], f"Teacher replay mismatch: {row['state_id']}"
        if gate:
            assert torch.equal(before, actions[165]), 'Readout changed selected suffix'
            same = probe(state, args, use_current_as_history=True)
            assert torch.count_nonzero(same['temporal_action_tokens']) == 0
            assert torch.equal(actions[165], suffix[165](state[:7], *args[1:]))
            write(folder / 'GATE.json', dict(readout_action_invariance=True, identical_world_action_change_zero=True, teacher_exact=True))
        old = read(row['label_file'])['errors_rmse8']
        errors = [float((actions[b][:, :8].float()-actions[300][:, :8].float()).square().mean().sqrt()) for b in (97, 165)]
        if old is not None: assert np.allclose(errors, old, rtol=0, atol=1e-7), (errors, old)
        # Prediction targets, isolated from FEATURES and generated after its receipt.
        labels = dict(distance_to165={str(b): float((actions[b][:, :8].float()-actions[165][:, :8].float()).square().mean(-1).sqrt().max()) for b in (97, 138)},
                      rmse_to165={str(b): float((actions[b][:, :8].float()-actions[165][:, :8].float()).square().mean().sqrt()) for b in (97, 138)},
                      errors_to300=errors, teacher_exact=True, features_sha256=sha(folder / 'FEATURES.npz'), nominal_label_calls_excluding_warmup_and_gates=601)
        save_npz(folder / 'ACTIONS.npz', **{f'action{b}': array(a[0]) for b, a in actions.items()})
        write(folder / 'LABELS.json', labels)
        probe.commit(state, args, actions[165])
        files = {n: sha(folder / n) for n in ('FEATURES.npz', 'FEATURES_COMPLETE.json', 'ACTIONS.npz', 'LABELS.json')}
        write(folder / 'COMPLETE.json', dict(manifest_sha256=sha(ROOT / 'MANIFEST.json'), files=files))
        receipts[str(folder / 'COMPLETE.json')] = sha(folder / 'COMPLETE.json')
        print('SIGNAL_STATE', index+1, len(cohort), row['state_id'], 'signal_ms', round(signal_ms, 3), flush=True)
    write(out / 'COMPLETE.json', dict(states=len(cohort), source_episodes=16, receipts=receipts, manifest_sha256=sha(ROOT / 'MANIFEST.json')))


if __name__ == '__main__':
    try: main()
    except BaseException as error:
        write(ROOT / 'jobs/FAILURE.json', dict(error=repr(error), traceback=traceback.format_exc()))
        raise
