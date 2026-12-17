"""Same-GPU real frozen-state equivalence and latency comparison, SCO only."""
import csv
import hashlib
import json
import math
import os
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from fastwam.models.wan22.ab_select import HeadKVSelector, load_prototypes, _heads
from cached_selector import CachedBShared

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'attempts' / os.environ['PERF_ATTEMPT']
OUT.mkdir(parents=True, exist_ok=True)
METHODS = ('Full', 'legacy60', 'cached60', 'legacy30', 'cached30')
METRICS = []
CONTROLS = []


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + '\n')


def close(a, b, label):
    delta = a.detach().float() - b.detach().float()
    row = dict(label=label, max_abs=float(delta.abs().max()), rmse=float(delta.square().mean().sqrt()))
    CONTROLS.append(row)
    dump('NUMERICAL_CHECKS.json', CONTROLS)
    assert torch.isfinite(a).all() and torch.isfinite(b).all(), row
    assert row['max_abs'] <= 1e-4 and row['rmse'] <= 1e-5, row


@torch.inference_mode()
def main():
    seal = json.loads((ROOT / 'MANIFEST.json').read_text())
    for rel, expected in seal['files'].items():
        assert sha(ROOT / rel) == expected, rel
    base = json.loads((ROOT / 'BASE_EXECUTION_MANIFEST.json').read_text())
    assets = base['assets']['robotwin']
    for key in ('checkpoint', 'stats', 'prototype'):
        assert sha(assets[key]) == assets[key + '_sha'], key
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(8)
    catalog = json.loads((ROOT / 'INPUTS.json').read_text())['states']
    # Prespecified: one early state from the reused episode_rank=1 per calibration task.
    states = [s for s in catalog if s['episode_rank'] == 1 and s['rollout_phase'] == 'early']
    assert len(states) == 12 and len({s['task_index'] for s in states}) == 12
    for state in states:
        assert sha(state['file']) == state['observation_sha256'], state['file']
    dump('SOURCE_MANIFEST.json', dict(experiment_sha=sha(ROOT/'MANIFEST.json'), assets=assets,
         frozen_base_code_sha=base['code_sha'], states=states, gpu=torch.cuda.get_device_name(0),
         torch=torch.__version__, precision='bfloat16', horizon=32, denoising_steps=10,
         compile=False, warmup_per_method=3, repetitions=6, timed_audit_hooks=False,
         input_scope='12 real frozen RoboTwin states; reused states, not new or task-heldout'))
    with initialize_config_dir(config_dir=str(ROOT/'source/configs'), version_base='1.3'):
        cfg = compose(config_name='sim_robotwin', overrides=[
            'task=robotwin_uncond_3cam_384_release_1e-4', f'ckpt={assets["checkpoint"]}',
            f'EVALUATION.dataset_stats_path={assets["stats"]}', f'EVALUATION.output_dir={OUT}',
            'EVALUATION.action_horizon=32','EVALUATION.num_inference_steps=10',
            'EVALUATION.sigma_shift=5.0','EVALUATION.compile_action_infer=false'])
    (OUT/'CONFIG.yaml').write_text(OmegaConf.to_yaml(cfg))
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda')
    model.load_checkpoint(assets['checkpoint'])
    model = model.to('cuda').eval()
    assert model.mot.num_layers == 30 and model.mot.num_heads == 24
    bank, metadata = load_prototypes(assets['prototype'])
    assert bank.shape == (30,24,4,128) and metadata['query_space'] == 'post_norm_post_rope'
    assert all(x > 0 for x in metadata['seen_per_layer'])

    def inputs(state):
        with np.load(state['file'], allow_pickle=False) as raw:
            return dict(prompt=str(raw['prompt'].item()), input_image=torch.from_numpy(raw['input_image'].copy()).to('cuda',model.torch_dtype),
                        proprio=torch.from_numpy(raw['proprio'].copy()).to('cuda',model.torch_dtype),
                        initial_noise=torch.from_numpy(raw['initial_noise'].copy()), seed=None,
                        action_horizon=32,num_inference_steps=10,sigma_shift=5.,rand_device='cpu',
                        tiled=False,compile_action_infer=False,return_sampling_metadata=False)

    def make(method):
        if method == 'Full': return None
        cls = CachedBShared if method.startswith('cached') else HeadKVSelector
        return cls(mode='B_shared', keep=60 if method.endswith('60') else 30, num_heads=24, prototypes=bank)

    def infer(method, kw, selector=None):
        selector = make(method) if selector is None else selector
        assert getattr(model.mot,'_ab_selector',None) is None
        model.mot._ab_selector = selector
        model.mot._ab_query_collector = None
        try: return model.infer_action(**kw)['action'], selector
        finally:
            model.mot._ab_selector = None
            model.mot._ab_query_collector = None

    # Untimed real QKV capture covers all 30 action layers.
    import fastwam.models.wan22.mot as mot_module
    original_attention = mot_module.flash_attention
    snapshots = {}; counts = [0]*30
    def capture(q,k,v,num_heads,ctx_mask=None,**kw):
        if q.shape[1] == 32:
            layer = sum(counts) % 30
            counts[layer] += 1
            assert q.shape == (1,32,3072) and k.shape == v.shape == (1,152,3072)
            if layer not in snapshots:
                snapshots[layer] = [x.detach().clone() for x in (q,k,v,ctx_mask)]
        return original_attention(q,k,v,num_heads,ctx_mask,**kw)
    first_kw = inputs(states[0])
    mot_module.flash_attention = capture
    try: plain, _ = infer('Full',first_kw)
    finally: mot_module.flash_attention = original_attention
    assert counts == [10]*30 and len(snapshots) == 30
    null = HeadKVSelector(mode='full', keep=120, num_heads=24)
    null_action,_ = infer('Full',first_kw,selector=null)
    close(null_action,plain,'full_selector_null_vs_plain')

    # Real tensors, including a restricted mask: verify Action KV and every mask entry.
    for keep in (60,30):
        for layer,(q,k,v,mask) in snapshots.items():
            vk,vv = k[:,:120],v[:,:120]
            ak,av = k[:,120:],v[:,120:]
            reference=HeadKVSelector(mode='B_shared',keep=keep,num_heads=24,prototypes=bank[layer:layer+1])
            cached=CachedBShared(mode='B_shared',keep=keep,num_heads=24,prototypes=bank[layer:layer+1])
            reference.prepare([vk],[vv]);cached.prepare([vk],[vv])
            assert torch.equal(reference.indices[0],cached.indices[0])
            for restricted in (False,True):
                m=mask.clone()
                if restricted:
                    m[:,1:120:3]=False
                    m[:,121::2]=False
                a=reference.attend(0,q,ak,av,vk,vv,m)
                b=cached.attend(0,q,ak,av,vk,vv,m)
                close(b,a,f'qkv_layer{layer}_keep{keep}_restricted{restricted}')
                idx=reference.indices[0]
                expected=torch.cat((m[:,:120][None,None].expand(1,24,32,120).gather(-1,idx[:,:,None,:].expand(1,24,32,keep)),m[:,120:][None,None].expand(1,24,32,32)),dim=-1)
                assert torch.equal(cached.masks[0].expand_as(expected),expected)
                assert torch.equal(cached.buffers[0][0][:,:,keep:],_heads(ak,24))
                assert torch.equal(cached.buffers[0][1][:,:,keep:],_heads(av,24))
                # A second step changes Action KV; stale action slots must not survive.
                a=reference.attend(0,q,ak+0.01,av+0.02,vk,vv,m)
                b=cached.attend(0,q,ak+0.01,av+0.02,vk,vv,m)
                close(b,a,f'qkv_second_step_layer{layer}_keep{keep}_restricted{restricted}')
    del snapshots

    kwargs = [inputs(s) for s in states]
    for si,kw in enumerate(kwargs):
        for keep in (60,30):
            ref,legacy=infer(f'legacy{keep}',kw)
            actual,cached=infer(f'cached{keep}',kw)
            close(actual,ref,f'action_state{states[si]["id"]}_keep{keep}')
            assert cached.calls == [10]*30 and cached.mask_builds == [1]*30
            assert all(torch.equal(x,y) for x,y in zip(cached.indices,legacy.indices))
        print('VALIDATED_STATE',states[si]['id'],flush=True)
    for keep in (60,30):
        reusable=make(f'cached{keep}')
        for si in (0,1,0):
            actual,cached=infer(f'cached{keep}',kwargs[si],selector=reusable)
            ref,legacy=infer(f'legacy{keep}',kwargs[si])
            close(actual,ref,f'reprepare_keep{keep}_state{states[si]["id"]}')
            assert all(torch.equal(x,y) for x,y in zip(cached.indices,legacy.indices))
            assert cached.calls == [10]*30 and cached.mask_builds == [1]*30
        assert reusable.prepare_calls == 3
    dump('EQUIVALENCE_PASSED.json',dict(passed=True,checks=len(CONTROLS),layers=30,states=12,keeps=[60,30],
         action_qkv_retained=32,mask_restriction_verified=True,observation_reset='A/B/A',max_abs=max(x['max_abs'] for x in CONTROLS)))

    # Symmetric warmup, then interleaved randomized order, no audit/timing hooks in total latency.
    for method in METHODS:
        for _ in range(3): infer(method,kwargs[0])
    torch.cuda.synchronize()
    rng=random.Random(20261013)
    with (OUT/'LATENCY.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['state_id','repeat','order','method','inference_ms']);writer.writeheader()
        for repeat in range(6):
            state_order=list(range(len(states)));rng.shuffle(state_order)
            for si in state_order:
                methods=list(METHODS);rng.shuffle(methods)
                for order,method in enumerate(methods):
                    torch.cuda.synchronize();t=time.perf_counter()
                    action,_=infer(method,kwargs[si])
                    torch.cuda.synchronize();ms=(time.perf_counter()-t)*1000
                    row=dict(state_id=states[si]['id'],repeat=repeat,order=order,method=method,inference_ms=ms)
                    METRICS.append(row);writer.writerow(row);f.flush()
            print('TIMING_REPEAT',repeat,'DONE',flush=True)
    # Stage diagnostics use CUDA events, separate from the primary uninstrumented totals.
    diagnostics=[]
    original_denoise=model._denoise_action_with_video_cache
    for si in range(3):
        for method in METHODS:
            events=[]
            def denoise(*args,**kw):
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record();result=original_denoise(*args,**kw);b.record();events.append((a,b));return result
            model._denoise_action_with_video_cache=denoise
            selector=make(method);prepare_events=[]
            if selector is not None:
                original_prepare=selector.prepare
                def prepare(*args,**kw):
                    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    a.record();result=original_prepare(*args,**kw);b.record();prepare_events.append((a,b));return result
                selector.prepare=prepare
            try: infer(method,kwargs[si],selector=selector)
            finally: model._denoise_action_with_video_cache=original_denoise
            torch.cuda.synchronize();assert len(events)==10
            diagnostics.append(dict(state_id=states[si]['id'],method=method,action_dit_ms=sum(a.elapsed_time(b) for a,b in events),prepare_ms=sum(a.elapsed_time(b) for a,b in prepare_events)))
    dump('STAGE_DIAGNOSTICS.json',diagnostics)
    grouped={method:[r['inference_ms'] for r in METRICS if r['method']==method] for method in METHODS}
    summary={m:dict(samples=len(v),mean_ms=statistics.mean(v),median_ms=statistics.median(v),p90_ms=sorted(v)[math.ceil(.9*len(v))-1]) for m,v in grouped.items()}
    for m,row in summary.items():
        row['latency_reduction_vs_full_percent']=100*(1-row['mean_ms']/summary['Full']['mean_ms'])
        if m.startswith('cached'):
            row['latency_reduction_vs_legacy_percent']=100*(1-row['mean_ms']/summary[m.replace('cached','legacy')]['mean_ms'])
    dump('SUMMARY.json',summary)
    lines=['# Cached B_shared performance','', 'Real RoboTwin frozen inputs; same GPU, eager BF16 H32/N10, unchanged full Video prefill. Twelve reused states, six repetitions/method/state after three warmup calls/method. End-to-end model call includes selector construction/prepare, but excludes upstream environment/image preprocessing. SR audit hooks are absent from every timed variant. These are inference latency measurements, not closed-loop SR or production speedup guarantees.','', '|Method|Mean ms|Median ms|P90 ms|Latency reduction vs Full|','|---|---:|---:|---:|---:|']
    for m,r in summary.items():lines.append(f'|{m}|{r["mean_ms"]:.2f}|{r["median_ms"]:.2f}|{r["p90_ms"]:.2f}|{r["latency_reduction_vs_full_percent"]:.2f}%|')
    lines+=['','Numerical equivalence passed before timing. Raw per-state samples, all-layer real QKV controls, restricted-mask checks, lifecycle checks, GPU metadata, hashes and separate CUDA-event stage diagnostics are saved alongside this report. Negative reductions mean slower.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    dump('COMPLETE.json',dict(complete=True,samples=len(METRICS),equivalence_passed=True))
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    try: main()
    except BaseException as exc:
        dump('FAILURE.json',dict(type=type(exc).__name__,message=str(exc)))
        raise
