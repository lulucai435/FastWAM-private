"""Real frozen-input inference profiling; execute only in an SCO GPU worker."""
import csv
import functools
import gzip
import hashlib
import json
import math
import os
import random
import statistics
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from fastwam.models.wan22.ab_select import HeadKVSelector, load_prototypes
from cached_selector import CachedBShared
import fastwam.models.wan22.mot as mot_module

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'attempts' / os.environ['PERF_ATTEMPT']
OUT.mkdir(parents=True, exist_ok=True)
METHODS = ('Full', 'legacy60', 'cached60', 'legacy30', 'cached30')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2)+'\n')


def write_csv(name, rows):
    if not rows:
        return
    with (OUT/name).open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check(a, b, name):
    d = a.float()-b.float()
    result = dict(label=name, max_abs=float(d.abs().max()), rmse=float(d.square().mean().sqrt()))
    assert torch.isfinite(a).all() and torch.isfinite(b).all(), result
    assert result['max_abs'] <= 1e-4 and result['rmse'] <= 1e-5, result
    return result


class Instrument:
    def __init__(self, model, mode):
        self.model, self.mode = model, mode
        self.undo, self.events, self.stack, self.shapes = [], [], [], []

    @contextmanager
    def region(self, name):
        self.stack.append(name)
        if self.mode == 'coarse':
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            try:
                yield
            finally:
                b.record()
                self.events.append((name, a, b))
                self.stack.pop()
        else:
            try:
                with torch.profiler.record_function('FW::'+name):
                    yield
            finally:
                self.stack.pop()

    def patch(self, obj, attr, name):
        old = getattr(obj, attr)
        @functools.wraps(old)
        def wrapped(*a, **kw):
            with self.region(name):
                return old(*a, **kw)
        setattr(obj, attr, wrapped)
        self.undo.append((obj, attr, old))

    def __enter__(self):
        m = self.model
        for obj, attr, name in [
            (m,'_encode_input_image_latents_tensor','image_vae'),
            (m,'encode_prompt','text_encoder'),
            (m,'_append_proprio_to_context','proprio'),
            (m.video_expert,'prepare','video_prepare'),
            (m.mot,'prefill_video_cache_tensor','video_prefill'),
            (m,'_denoise_action_with_video_cache','action_dit'),
            (m.infer_action_scheduler,'build_inference_schedule','scheduler'),
            (m.infer_action_scheduler,'step','scheduler')]:
            self.patch(obj,attr,name)
        if self.mode == 'detail':
            for family, expert in [('video',m.video_expert),('action',m.action_expert)]:
                for block in expert.blocks:
                    for part in ('q','k','v'):
                        self.patch(getattr(block.self_attn,part),'forward',family+'.self_qkv_projection')
                    self.patch(block.self_attn.o,'forward',family+'.self_output_projection')
                    self.patch(block.ffn,'forward',family+'.mlp')
                    self.patch(block.cross_attn,'forward',family+'.cross_other')
                    for part in ('q','o'):
                        self.patch(getattr(block.cross_attn,part),'forward',family+'.cross_qo_projection')
                    for part in ('k','v'):
                        self.patch(getattr(block.cross_attn,part),'forward',family+'.cross_kv_projection')
            self.patch(m.action_expert,'prepare','action.prepare')
            self.patch(m.action_expert,'post','action.post')
            old_rope = mot_module.rope_apply
            def rope(*a,**kw):
                family = 'action' if 'action_dit' in self.stack else 'video'
                with self.region(family+'.rope'):
                    return old_rope(*a,**kw)
            mot_module.rope_apply=rope
            self.undo.append((mot_module,'rope_apply',old_rope))
            old_sdpa = F.scaled_dot_product_attention
            def sdpa(q,k,v,*a,**kw):
                family = 'action' if 'action_dit' in self.stack else ('video' if 'video_prefill' in self.stack else 'other')
                cross = any('.cross_' in x for x in self.stack)
                name = family+('.cross_sdpa' if cross else '.mixed_sdpa')
                if family in ('action','video'):
                    mask=kw.get('attn_mask',a[0] if a else None)
                    self.shapes.append(dict(category=name,q=list(q.shape),k=list(k.shape),v=list(v.shape),
                                            q_stride=list(q.stride()),k_stride=list(k.stride()),
                                            mask=None if mask is None else list(mask.shape)))
                with self.region(name):
                    return old_sdpa(q,k,v,*a,**kw)
            F.scaled_dot_product_attention=sdpa
            self.undo.append((F,'scaled_dot_product_attention',old_sdpa))
        return self

    def selector(self, sel):
        if sel is not None:
            self.patch(sel,'prepare','selection_prepare')
            if self.mode == 'detail':
                self.patch(sel,'attend','action.kv_assembly')

    def __exit__(self,*exc):
        for obj,attr,old in reversed(self.undo):
            setattr(obj,attr,old)

    def coarse_results(self):
        totals=defaultdict(float); counts=Counter()
        for name,a,b in self.events:
            totals[name]+=a.elapsed_time(b);counts[name]+=1
        assert counts['action_dit']==10 and counts['video_prefill']==1
        return dict(totals),dict(counts)


def event_category(e):
    node=e
    while node is not None:
        if node.name.startswith('FW::'):
            name=node.name[4:]
            if name=='action_dit':
                return 'action.kv_assembly' if e.name=='aten::cat' else 'action.norm_gate_other'
            if name=='video_prefill':
                return 'video.norm_gate_other'
            return name
        node=node.cpu_parent
    return 'outside_ranges'


def summarize_profile(prof, method, sid):
    rows=defaultdict(lambda:dict(device_us=0.,cpu_self_us=0.,ops=0))
    operations=defaultdict(lambda:dict(device_us=0.,cpu_self_us=0.,calls=0))
    for e in prof.events():
        if e.device_type != torch.autograd.DeviceType.CPU:
            continue
        cat=event_category(e)
        dt=float(e.self_device_time_total)
        ct=float(e.self_cpu_time_total)
        rows[cat]['device_us']+=dt; rows[cat]['cpu_self_us']+=ct;rows[cat]['ops']+=1
        operations[(cat,e.name)]['device_us']+=dt
        operations[(cat,e.name)]['cpu_self_us']+=ct
        operations[(cat,e.name)]['calls']+=1
    path=OUT/f'trace_{method}_state{sid}.json'
    prof.export_chrome_trace(str(path))
    trace=json.loads(path.read_text())
    gpu=[e for e in trace['traceEvents'] if e.get('ph')=='X' and e.get('cat') in ('kernel','gpu_memcpy','gpu_memset')]
    assert gpu, 'No CUDA kernel activity: profiler unavailable'
    intervals=sorted((e['ts'],e['ts']+e['dur']) for e in gpu)
    busy=0.;start,end=intervals[0]
    for a,b in intervals[1:]:
        if a>end:
            busy+=end-start;start,end=a,b
        else:
            end=max(end,b)
    busy+=end-start
    total=sum(e['dur'] for e in gpu)
    assigned=sum(v['device_us'] for v in rows.values())
    # Inclusive CPU/record ranges must not double-count GPU work.
    discrepancy=abs(assigned-total)/max(total,1.)
    assert discrepancy < .02, dict(assigned=assigned,trace=total,relative_error=discrepancy)
    kernel_totals=defaultdict(lambda:dict(us=0.,calls=0))
    for e in gpu:
        kernel_totals[e['name']]['us']+=e['dur'];kernel_totals[e['name']]['calls']+=1
    with gzip.open(str(path)+'.gz','wt') as f:
        json.dump(trace,f)
    path.unlink()
    result=dict(method=method,state_id=sid,categories=dict(rows),device_sum_ms=total/1000,
                gpu_busy_union_ms=busy/1000,gpu_first_to_last_ms=(max(b for a,b in intervals)-intervals[0][0])/1000,
                attribution_relative_error=discrepancy,
                top_kernels=[dict(name=k,**v) for k,v in sorted(kernel_totals.items(),key=lambda x:-x[1]['us'])[:30]])
    ops=[dict(method=method,state_id=sid,category=c,operator=n,**v) for (c,n),v in operations.items()]
    return result,ops


@torch.inference_mode()
def main():
    for rel,expected in json.loads((ROOT/'MANIFEST.json').read_text())['files'].items():
        assert sha(ROOT/rel)==expected,rel
    base=json.loads((ROOT/'BASE_EXECUTION_MANIFEST.json').read_text());assets=base['assets']['robotwin']
    for key in ('checkpoint','stats','prototype'):
        assert sha(assets[key])==assets[key+'_sha'],key
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    states=[s for s in json.loads((ROOT/'INPUTS.json').read_text())['states'] if s['episode_rank']==1 and s['rollout_phase']=='early']
    assert len(states)==12
    for s in states: assert sha(s['file'])==s['observation_sha256']
    dump('SOURCE_MANIFEST.json',dict(experiment_sha=sha(ROOT/'MANIFEST.json'),base_code_sha=base['code_sha'],assets=assets,
         states=states,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,horizon=32,steps=10,compile=False,
         scope='model.infer_action; excludes upstream camera preprocessing and simulator; reused real states'))
    with initialize_config_dir(config_dir=str(ROOT/'source/configs'),version_base='1.3'):
        cfg=compose(config_name='sim_robotwin',overrides=['task=robotwin_uncond_3cam_384_release_1e-4',
            f'ckpt={assets["checkpoint"]}',f'EVALUATION.dataset_stats_path={assets["stats"]}',f'EVALUATION.output_dir={OUT}',
            'EVALUATION.action_horizon=32','EVALUATION.num_inference_steps=10','EVALUATION.sigma_shift=5.0',
            'EVALUATION.compile_action_infer=false'])
    (OUT/'CONFIG.yaml').write_text(OmegaConf.to_yaml(cfg))
    model=instantiate(cfg.model,model_dtype=torch.bfloat16,device='cuda')
    model.load_checkpoint(assets['checkpoint']);model=model.to('cuda').eval()
    assert model.mot.num_layers==30 and model.mot.num_heads==24
    bank,meta=load_prototypes(assets['prototype'])
    assert bank.shape==(30,24,4,128) and meta['query_space']=='post_norm_post_rope'
    assert all(x>0 for x in meta['seen_per_layer'])
    def make(method):
        if method=='Full':return None
        cls=CachedBShared if method.startswith('cached') else HeadKVSelector
        return cls(mode='B_shared',keep=60 if method.endswith('60') else 30,num_heads=24,prototypes=bank)
    kwargs=[]
    for state in states:
        with np.load(state['file'],allow_pickle=False) as raw:
            kwargs.append(dict(prompt=str(raw['prompt'].item()),input_image=torch.from_numpy(raw['input_image'].copy()).to('cuda',model.torch_dtype),
                proprio=torch.from_numpy(raw['proprio'].copy()).to('cuda',model.torch_dtype),initial_noise=torch.from_numpy(raw['initial_noise'].copy()),
                seed=None,action_horizon=32,num_inference_steps=10,sigma_shift=5.,rand_device='cpu',tiled=False,compile_action_infer=False))
    def infer(method,kw,inst=None):
        sel=make(method)
        if inst is not None: inst.selector(sel)
        assert getattr(model.mot,'_ab_selector',None) is None
        model.mot._ab_selector=sel;model.mot._ab_query_collector=None
        try:return model.infer_action(**kw)['action']
        finally:model.mot._ab_selector=None;model.mot._ab_query_collector=None
    for method in METHODS:
        for _ in range(3):infer(method,kwargs[0])
    print('WARMUP_DONE',flush=True)
    refs={};latency=[];rng=random.Random(20261015)
    for rep in range(3):
        order=list(range(12));rng.shuffle(order)
        for si in order:
            methods=list(METHODS);rng.shuffle(methods)
            for method in methods:
                torch.cuda.synchronize();t=time.perf_counter()
                action=infer(method,kwargs[si]);torch.cuda.synchronize()
                latency.append(dict(method=method,state_id=states[si]['id'],repeat=rep,wall_ms=(time.perf_counter()-t)*1000))
                refs[(method,si)]=action.clone()
        write_csv('LATENCY.csv',latency);print('TIMING_REPEAT',rep,flush=True)
    checks=[]
    for si in range(12):
        for keep in (60,30):checks.append(check(refs[(f'cached{keep}',si)],refs[(f'legacy{keep}',si)],f'cached_vs_legacy_{keep}_{si}'))
    coarse=[]
    for rep in range(2):
        for si in range(12):
            methods=list(METHODS);rng.shuffle(methods)
            for method in methods:
                with Instrument(model,'coarse') as inst:
                    torch.cuda.synchronize();t=time.perf_counter()
                    action=infer(method,kwargs[si],inst);torch.cuda.synchronize()
                    wall=(time.perf_counter()-t)*1000
                parts,counts=inst.coarse_results()
                parts={k:parts.get(k,0.) for k in ('image_vae','text_encoder','proprio','video_prepare','video_prefill','selection_prepare','action_dit','scheduler')}
                coarse.append(dict(method=method,state_id=states[si]['id'],repeat=rep,wall_ms=wall,**parts,
                                   unassigned_wall_ms=wall-sum(parts.values())))
                checks.append(check(action,refs[(method,si)],f'coarse_{method}_{si}_{rep}'))
        write_csv('COARSE.csv',coarse);print('COARSE_REPEAT',rep,flush=True)
    dump('NUMERICAL_CHECKS.json',checks)
    details=[];ops=[];shape_rows=[]
    for si in range(3):
        methods=list(METHODS);rng.shuffle(methods)
        for method in methods:
            with Instrument(model,'detail') as inst:
                torch.cuda.synchronize()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                                            record_shapes=False,profile_memory=False,with_stack=False) as prof:
                    action=infer(method,kwargs[si],inst);torch.cuda.synchronize()
            checks.append(check(action,refs[(method,si)],f'profiler_{method}_{si}'))
            counts=Counter(s['category'] for s in inst.shapes)
            assert counts['action.mixed_sdpa']==300 and counts['action.cross_sdpa']==300,counts
            mixed=[s for s in inst.shapes if s['category']=='action.mixed_sdpa']
            sk=152 if method=='Full' else (92 if method.endswith('60') else 62)
            assert all(s['q']==[1,24,32,128] and s['k']==[1,24,sk,128] for s in mixed)
            shape_rows.append(dict(method=method,state_id=states[si]['id'],counts=dict(counts),calls=inst.shapes))
            row,operator_rows=summarize_profile(prof,method,states[si]['id'])
            details.append(row);ops.extend(operator_rows)
            dump('DETAIL.json',details);dump('RUNTIME_SHAPES.json',shape_rows);dump('NUMERICAL_CHECKS.json',checks)
            write_csv('OPERATORS.csv',ops)
            print('PROFILE_DONE',method,states[si]['id'],'device_ms',row['device_sum_ms'],flush=True)
            del prof
    summary={}
    for method in METHODS:
        v=[r['wall_ms'] for r in latency if r['method']==method]
        cr=[r for r in coarse if r['method']==method];dr=[r for r in details if r['method']==method]
        cats=sorted({c for r in dr for c in r['categories']})
        summary[method]=dict(wall_mean_ms=statistics.mean(v),wall_median_ms=statistics.median(v),wall_p90_ms=sorted(v)[math.ceil(.9*len(v))-1],
            coarse_mean_ms={k:statistics.mean(r[k] for r in cr) for k in cr[0] if k not in ('method','state_id','repeat')},
            kernel_mean_ms={c:statistics.mean(r['categories'].get(c,{}).get('device_us',0.)/1000 for r in dr) for c in cats},
            device_sum_mean_ms=statistics.mean(r['device_sum_ms'] for r in dr),
            gpu_busy_union_mean_ms=statistics.mean(r['gpu_busy_union_ms'] for r in dr),
            profiled_gpu_span_mean_ms=statistics.mean(r['gpu_first_to_last_ms'] for r in dr))
    dump('SUMMARY.json',summary)
    lines=['# RoboTwin inference time breakdown','',
        'Real frozen inputs, H100 allocation recorded in worker.log, BF16 eager H32/N10. Twelve reused states, three warmup calls/method and three timed repetitions/state/method. Model-call scope excludes upstream camera preprocessing, simulator, and cold model loading. All five methods share the same input/prompt/proprio/noise. Original SR source is unchanged.','',
        '## Uninstrumented wall latency','', '| Method | Mean ms | Median ms | P90 ms |','|---|---:|---:|---:|']
    for m,s in summary.items():lines.append(f'|{m}|{s["wall_mean_ms"]:.3f}|{s["wall_median_ms"]:.3f}|{s["wall_p90_ms"]:.3f}|')
    lines+=['','## Coarse stage CUDA elapsed times','',
        '12 states x 2 repetitions/method. Coarse event ranges include any host launch gaps within a range. They are diagnostic elapsed times, not isolated GPU kernel times. Last row is unassigned wall time, not measured CPU-only time.','',
        '| Stage (ms/inference) | '+' | '.join(METHODS)+' |','|---|'+'---:|'*len(METHODS)]
    for key in summary['Full']['coarse_mean_ms']:
        lines.append('|'+key+'|'+'|'.join(f'{summary[m]["coarse_mean_ms"][key]:.3f}' for m in METHODS)+'|')
    lines+=['','## Exclusive GPU operator time','',
        'Three prespecified real states/method. Exclusive device times assigned to innermost ranges, checked against Chrome GPU kernel/memcpy/memset totals (<2% discrepancy). These kernel sums exclude GPU idle/launch gaps and must not be added to the coarse table. Profiler changes scheduling and adds host overhead; its wall span is not normal inference latency.','',
        '| Category (ms/inference) | '+' | '.join(METHODS)+' |','|---|'+'---:|'*len(METHODS)]
    for cat in sorted({c for s in summary.values() for c in s['kernel_mean_ms']}):
        lines.append('|'+cat+'|'+'|'.join(f'{summary[m]["kernel_mean_ms"].get(cat,0.):.3f}' for m in METHODS)+'|')
    lines+=['','The pruned part is action.mixed_sdpa, including SDPA-internal mask handling. action.kv_assembly covers selector gather/copy/layout work outside SDPA; Full includes KV concatenation. Context cross-attention projections and MLP are not reduced by Video KV pruning. Exact GPU kernel names and full runtime shapes are in DETAIL.json and RUNTIME_SHAPES.json.','',
        f'Numerical checks passed: {len(checks)}; maximum action absolute deviation {max(r["max_abs"] for r in checks)}. Frozen equivalence does not replace closed-loop SR.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    dump('COMPLETE.json',dict(complete=True,latency_samples=len(latency),coarse_samples=len(coarse),profile_calls=len(details),checks=len(checks)))
    print('COMPLETE',flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        dump('FAILURE.json',dict(type=type(exc).__name__,message=str(exc)))
        raise
