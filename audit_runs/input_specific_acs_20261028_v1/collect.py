"""Per-input Full residual profiles and paired offline cached execution."""
import traceback
import numpy as np
import torch
from trial import *
from scheduling import solve,score

@torch.inference_mode()
def main():
    from model_io import load_model,inputs
    from runtime import ActionLoop,TraceCollector,adapt_infer
    from diagnostics import similarity_metrics
    from video_policy import PromptCache
    from signals import Capture
    rows=read(ROOT/'INPUTS.json');bank=read(ROOT/'SCHEDULES.json')['global_plans']
    pending=[s for s in rows if not checked(ROOT/'collected'/f"{s['id']:05d}")]
    if not pending:return
    out=ROOT/'jobs/main';model,meta=load_model(out);model.encode_prompt=PromptCache(model.encode_prompt)
    dump(out/f'RUNTIME_{os.environ.get("TRIAL_ATTEMPT","local")}.json',dict(**meta,privileged_full_profile=True,sr_measured=False,deployment_latency_measured=False))
    global_loops={b:ActionLoop(model,mask=bank[str(b)]['mask']) for b in BUDGETS}
    gated=set()
    for s in pending:
        folder=ROOT/'collected'/f"{s['id']:05d}";folder.mkdir(parents=True,exist_ok=True)
        kw=inputs(s);capture=Capture(model)
        ref=adapt_infer(model,capture)(**kw)['action'].float().numpy().copy();args=capture.args
        archive=INDICATORS/'collected/world/test'/f"{s['id']:05d}"
        receipt=read(archive/'COMPLETE.json');assert receipt['input_sha256']==s['observation_sha256']
        for n,h in receipt['files'].items():assert sha(archive/n)==h
        with np.load(archive/'arrays.npz') as a:
            np.testing.assert_array_equal(ref,a['reference']);archived=a['normal_actions'].copy()
        anchor=s['episode_index'] not in gated
        if anchor:np.testing.assert_array_equal(ref,model.infer_action(**kw)['action'].float().numpy())
        collector=TraceCollector();loop=ActionLoop(model,observer=collector)
        full=loop(*args)[0].float().cpu().numpy().copy();np.testing.assert_array_equal(ref,full)
        trace=collector.finish();assert all(torch.isfinite(v).all() for v in trace.values())
        metrics=similarity_metrics(trace['residual']);sim=metrics['cosine']
        assert sim.shape==(30,10,10) and np.isfinite(sim).all()
        trace_meta=dict(shape=list(trace['residual'].shape),dtype=str(trace['residual'].dtype),
            residual_sha256=__import__('hashlib').sha256(trace['residual'].view(torch.int16).numpy().tobytes()).hexdigest())
        # Break observer/step closure cycles before the next state; full traces are large.
        collector.entries.clear();loop.steps.clear();loop.observer=None
        del collector,loop,trace,full
        results={};plans={}
        for b in BUDGETS:
            gmask=np.asarray(bank[str(b)]['mask'],dtype=bool)
            mask,repairs=solve(sim,b)
            np.testing.assert_array_equal((~mask).sum(0),(~gmask).sum(0))
            assert not mask[0].any() and not mask[1,:3].any() and not mask.all(1).any()
            g=global_loops[b](*args)[0].float().cpu().numpy().copy()
            np.testing.assert_array_equal(g,archived[(0,25,40,50,60,65,70,75).index(b)])
            individual=ActionLoop(model,mask=mask.tolist())
            a=individual(*args)[0].float().cpu().numpy().copy();assert np.isfinite(a).all()
            if np.array_equal(mask,gmask):np.testing.assert_array_equal(a,g)
            if anchor:
                np.testing.assert_array_equal(a,individual(*args)[0].float().cpu().numpy())
                np.testing.assert_array_equal(g,global_loops[b](*args)[0].float().cpu().numpy())
            plans[str(b)]=dict(mask=mask.tolist(),calls=int((~mask).sum()),changed_cells=int((mask!=gmask).sum()),repairs=repairs,
                global_score_on_input_profile=score(sim,gmask),input_schedule_score=score(sim,mask))
            results[f'global_{b}']=g;results[f'input_{b}']=a
        save_npz(folder/'arrays.npz',reference=ref,**results)
        save_npz(folder/'similarities.npz',**metrics)
        dump(folder/'SCHEDULES.json',plans)
        dump(folder/'STATE.json',dict(input=s,trace=trace_meta,privileged=True,
            full_and_trace_exact=True,global_archive_exact=True,repeat_cache_reset_gate=anchor,
            profile_source='Full residuals of THIS evaluated input, including future denoise steps'))
        seal(folder,['arrays.npz','similarities.npz','SCHEDULES.json','STATE.json'],input_sha256=s['observation_sha256'])
        gated.add(s['episode_index'])
        progress=dict(completed_states=sum((ROOT/'collected'/f"{r['id']:05d}"/'COMPLETE.json').exists() for r in rows),total_states=len(rows),last_state=s['id'],task=s['task_index'])
        dump(out/'PROGRESS.json',progress);print('PROGRESS',progress,flush=True)

if __name__=='__main__':
    try:
        main()
        from analyze import main as analyze
        analyze()
    except BaseException as e:
        dump(ROOT/'jobs/main'/f'FAILURE_{os.environ.get("TRIAL_ATTEMPT","local")}.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
