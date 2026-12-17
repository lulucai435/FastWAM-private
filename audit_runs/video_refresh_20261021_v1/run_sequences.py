import argparse
from pathlib import Path
import random
import time
import numpy as np
import torch
from experiment import ROOT,read,dump,checked,seal,verify,global_loop,errors,summary,csv_write
from model_io import load_model,inputs,counters
from legacy_runtime import adapt_infer
from video_policy import VideoPolicy


def methods(kind):
    configs={'fresh':(1,0.)}
    for p in (2,3,4):configs[f'hold_{p}']=(p,0.)
    if kind=='predict':
        for p in (2,3,4):
            configs[f'linear_{p}']=(p,1.)
            configs[f'damped_{p}']=(p,.5)
    return configs


@torch.inference_mode()
def run(attempt,kind):
    verify();checked(attempt/'inputs')
    records=read(attempt/'inputs/inputs.json');assert len(records)==409
    out=attempt/'results';out.mkdir(exist_ok=False)
    model,meta=load_model(out)
    kwargs={s['id']:inputs(s) for s in records}
    original=model.mot.prefill_video_cache_tensor
    graph=global_loop(model);infer=adapt_infer(model,graph)
    references={};gates=[]
    # Warm every input signature and record fresh-Global50 references before timing.
    fresh=VideoPolicy(original)
    model.mot.prefill_video_cache_tensor=fresh
    for s in records:
        kw=kwargs[s['id']];ref=infer(**kw)['action'];references[s['id']]=ref.clone()
        if s['sequence_index']==0:
            assert torch.equal(ref,infer(**kw)['action'])
            cache=fresh.history[-1][1]
            model.mot.prefill_video_cache_tensor=lambda **kw:cache
            replay=infer(**kw)['action']
            assert torch.equal(replay,ref),'same KV replay differs'
            model.mot.prefill_video_cache_tensor=fresh
            gates.append(dict(episode=s['episode_index'],same_kv_max_abs=0.))
        if s['id']%40==0:print('REFERENCE',kind,s['id'],flush=True)
    graph.allow_capture=False;before=counters()
    # Feature drift summaries are descriptive and computed outside timing.
    drift={};previous=None
    for s in records:
        kw=kwargs[s['id']]
        if s['sequence_index']==0:previous=kw
        drift[s['id']]=dict(image_change=float((kw['input_image'].float()-previous['input_image'].float()).abs().mean()),
            proprio_change=float((kw['proprio'].float()-previous['proprio'].float()).square().mean().sqrt()))
        previous=kw
    configs=methods(kind);rows=[];actions={};first_actions={};rng=random.Random(20261021)
    run_counts=[]
    for rep in range(3):
        order=list(configs);rng.shuffle(order)
        for name in order:
            period,gain=configs[name];policy=VideoPolicy(original,period,gain)
            model.mot.prefill_video_cache_tensor=policy
            episode=None
            for s in records:
                if s['episode_index']!=episode:
                    if episode is not None:
                        run_counts.append(dict(method=name,repeat=rep,episode=episode,fresh=policy.fresh_calls,reused=policy.reuse_calls))
                    episode=s['episode_index'];policy.reset()
                kw=kwargs[s['id']]
                torch.cuda.synchronize();start=time.perf_counter()
                action=infer(**kw)['action']
                torch.cuda.synchronize();wall=(time.perf_counter()-start)*1000
                info=policy.last_info
                assert info['index']==s['sequence_index']
                d=errors(action,references[s['id']])
                if name=='fresh' or info['refresh']:
                    assert torch.equal(action,references[s['id']]),('fresh result differs',name,s['id'],d)
                key=f'{name}_{s["id"]}'
                if rep==0:first_actions[key]=action.clone();actions[key]=action.numpy().copy()
                else:assert torch.equal(first_actions[key],action),('repetition differs',key)
                rows.append(dict(method=name,repeat=rep,state_id=s['id'],task=s['task_index'],
                    episode=episode,frame=s['frame_index'],phase_fraction=s['frame_index']/max(s['episode_length']-1,1),
                    period=period,gain=gain,wall_ms=wall,**info,**d,**drift[s['id']]))
            run_counts.append(dict(method=name,repeat=rep,episode=episode,fresh=policy.fresh_calls,reused=policy.reuse_calls))
            csv_write(out/'rows.csv',rows);dump(out/'counts.json',run_counts)
            print('SEQUENCE_DONE',kind,rep,name,flush=True)
    assert counters()==before,'Compiler activity during measured sequences'
    assert not counters().get('graph_break',{})
    assert len(rows)==409*3*len(configs)
    # Count rates explicitly include two fresh bootstrap calls per episode.
    by_method={}
    for name in configs:
        allrows=[r for r in rows if r['method']==name]
        unique=[r for r in allrows if r['repeat']==0]
        timings=[]
        for s in records:
            same=[r for r in allrows if r['state_id']==s['id']]
            timings.append(dict(same[0],wall_ms=float(np.median([x['wall_ms'] for x in same]))))
        by_method[name]=dict(all_states=summary(timings),
            reuse_only=summary([r for r in timings if not r['refresh']]) if name!='fresh' else None,
            per_task={str(t):summary([r for r in timings if r['task']==t]) for t in range(12)},
            by_age={str(age):summary([r for r in timings if r['cache_age']==age]) for age in sorted({r['cache_age'] for r in timings})},
            fresh_calls=sum(r['refresh'] for r in unique),reused_calls=sum(not r['refresh'] for r in unique))
    baseline=by_method['fresh']['all_states']['wall_ms']['mean']
    for v in by_method.values():v['model_wall_reduction_vs_fresh']=1-v['all_states']['wall_ms']['mean']/baseline
    meta.update(kind=kind,action='Compile+Graph Global50',video='native eager dense prefill on refresh',
        stride=8,repetitions=3,states=409,episodes=12,compile_before=before,compile_after=counters(),
        action_graph_captures=graph.capture_count,action_graph_setup_seconds=graph.capture_seconds,
        latency_scope='infer_action including current VAE, text/proprio, prediction/cache maintenance, action and CPU return; excludes input decoding, H2D setup, diagnostics and serialization',
        limitations=['Offline recorded demonstration replay, not closed-loop SR',
          'Observed transitions follow recorded actions, not candidate predicted actions',
          'Old KV includes old implicit proprio/context; explicit action context always current',
          'Only last two genuinely refreshed KV are extrapolated; no teacher refresh at skipped steps',
          'Predictors are simple temporal baselines, not JEPA or action-conditioned learned models',
          'Full current VAE still runs even on reuse; video DiT only is skipped'])
    dump(out/'runtime_config.json',meta);dump(out/'summary.json',by_method);dump(out/'gates.json',gates)
    np.savez(out/'actions.npz',**actions)
    np.savez(out/'reference_actions.npz',**{str(k):v.numpy() for k,v in references.items()})
    lines=['# Sequential video KV '+kind,'',
       'Action side fixed to Compile+Graph Global50. Offline RoboTwin demonstration replay: 12 episodes, 409 states, stride 8.',
       'Errors are relative to fresh-video Global50, not ground-truth actions or native Full. No SR measured.',
       'Wall values: median of 3 repeats per state, then mean; include refresh/bootstrap costs.',
       '', '| Method | Wall ms | Reduction | Mean RMSE first8 | P90 RMSE first8 | Mean RMSE32 | Fresh / 409 |',
       '|---|---:|---:|---:|---:|---:|---:|']
    for name,v in by_method.items():
        x=v['all_states'];lines.append(f"| {name} | {x['wall_ms']['mean']:.3f} | {v['model_wall_reduction_vs_fresh']:.2%} | {x['rmse8']['mean']:.6f} | {x['rmse8']['p90']:.6f} | {x['rmse32']['mean']:.6f} | {v['fresh_calls']} |")
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    seal(out,['CONFIG.yaml','runtime_config.json','summary.json','gates.json','rows.csv','counts.json','actions.npz','reference_actions.npz','REPORT.md'],
        rows=len(rows),kind=kind,status='complete',sr_measured=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--attempt',type=Path,required=True);p.add_argument('--kind',choices=['reuse','predict'],required=True)
    a=p.parse_args();run(a.attempt,a.kind)
