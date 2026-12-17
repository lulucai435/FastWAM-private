"""Four training-state pairs: feature parity, chosen-action history and timing."""
import hashlib
import time
import numpy as np
import torch
from common import ROOT, SOURCE, read, write, sha, protocol
from model_io import load_model, counters
from legacy_runtime import adapt_infer
from video_policy import PrefillGraph, PromptCache
from revision_router import Router
from decision import revision_summary


def inputs(row):
    meta = read(row['feature_file'])
    assert sha(row['input_file']) == meta['inputs_sha256']
    with np.load(row['input_file'], allow_pickle=False) as d:
        return dict(prompt=str(d['prompt'].item()),
            input_image=torch.from_numpy(d['input_image'].copy()).to('cuda', getattr(torch, meta['input_dtypes']['input_image'].split('.')[-1])),
            proprio=torch.from_numpy(d['proprio'].copy()).to('cuda', getattr(torch, meta['input_dtypes']['proprio'].split('.')[-1])),
            initial_noise=torch.from_numpy(d['initial_noise'].copy()), seed=None, action_horizon=32,
            num_inference_steps=10, sigma_shift=5., rand_device='cpu', tiled=False, compile_action_infer=False)


def digest(action): return hashlib.sha256(action.float().cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def main():
    out = ROOT / 'benchmark'; out.mkdir(exist_ok=True)
    print('REVISION_MODEL_LOADING', flush=True)
    model, meta = load_model(out)
    print('REVISION_MODEL_READY', flush=True)
    import torch._dynamo.config as dc
    dc.cache_size_limit = 256; dc.accumulated_cache_size_limit = 1024
    video = PrefillGraph(model.mot.prefill_video_cache_tensor)
    model.mot.prefill_video_cache_tensor = video; model.encode_prompt = PromptCache(model.encode_prompt)
    router = Router(model, 'revision'); infer = adapt_infer(model, router)
    cohort = read(SOURCE / 'COHORT.json')['rows']; cases = []
    for task in protocol()['tasks']:
        print('REVISION_RUNTIME_CASE_START', task, flush=True)
        rows = sorted([r for r in cohort if r['task'] == task and r['scene_id'] == 0 and r['plan_index'] < 2], key=lambda r:r['plan_index'])
        assert len(rows) == 2
        kw = [inputs(r) for r in rows]
        for c in kw:
            router.prompt = c['prompt']; router.proprio = c['proprio'].float().cpu().numpy(); router.warming = True
            try: infer(**c)
            finally: router.warming = False
        router.freeze(); video.graph.allow_capture = False
        def call(index):
            c = kw[index]; router.prompt = c['prompt']; router.proprio = c['proprio'].float().cpu().numpy()
            result = infer(**c); router.previous_digest = digest(result['action']); return result['action']
        router.method = 'revision'; router.reset_episode(task, 0, 42); router.force_budget = 165
        a0 = call(0); assert digest(a0) == rows[0]['teacher_action_sha256']
        a1 = call(1); assert digest(a1) == rows[1]['teacher_action_sha256']
        folder = SOURCE / 'collection' / task / '0000' / '0001'
        with np.load(folder / 'FEATURES.npz', allow_pickle=False) as f:
            expected = np.r_[f['baseline41'], f['plan_revision']]
            clean8 = f['cached_clean8'].copy()
        np.testing.assert_allclose(router.last['selector_features'], expected, rtol=2e-6, atol=1e-7)
        assert router.last['history_action_sha256'] == digest(a0)
        router.reset_episode(task, 0, 42); router.force_budget = 97
        low0 = call(0); router.force_budget = 165; call(1)
        np.testing.assert_allclose(router.last['selector_features'][-4:], revision_summary(clean8, low0.float().numpy()), rtol=2e-6, atol=1e-7)
        measurements = {m: [] for m in ('fixed97', 'revision', 'fixed138', 'fixed165')}; reference = None
        previous = a0.to(device=model.device, dtype=torch.float32).unsqueeze(0).clone()
        for repeat in range(4):
            methods = list(measurements)
            if repeat % 2: methods.reverse()
            for method in methods:
                router.method = method; router.force_budget = 97 if method == 'revision' else None
                router.previous = previous.clone(); router.previous_prompt = kw[1]['prompt']; router.plan_index = 1
                router.previous_digest = digest(a0)
                before = counters(); torch.cuda.synchronize(); start = time.perf_counter()
                c = kw[1]; router.prompt = c['prompt']; router.proprio = c['proprio'].float().cpu().numpy()
                action = infer(**c)['action']; torch.cuda.synchronize(); ms = (time.perf_counter() - start) * 1000
                assert before == counters(), 'Compilation in measured inference'
                if repeat: measurements[method].append(ms)
                if method in ('fixed97', 'revision'):
                    if reference is None: reference = action.clone()
                    else: assert torch.equal(reference, action), 'Readout changed same-budget action'
        medians = {m: float(np.median(v)) for m, v in measurements.items()}
        cases.append(dict(task=task, scene_id=0, numerical_gates=router.gate,
            teacher_actions_exact=True, feature_parity=True, selected97_history_verified=True,
            timing_ms=measurements, medians_ms=medians,
            revision_extra_ms=medians['revision'] - medians['fixed97'],
            forced97_revision_speedup_vs165=medians['fixed165'] / medians['revision']))
        print('REVISION_RUNTIME_CASE', task, medians, flush=True)
    value = dict(cases=cases, runtime=meta, fit_sha256=sha(ROOT / 'deployment/FIT.json'),
        limitation='Training inputs; forced97 timing isolates selector overhead, not closed-loop speedup.')
    write(out / 'RESULTS.json', value)
    write(out / 'COMPLETE.json', dict(passed=True, cases=len(cases), results_sha256=sha(out / 'RESULTS.json')))


if __name__ == '__main__': main()
