"""Paired same-input GPU experiment with exact archive and cache-reset gates."""
import traceback
import numpy as np
import torch
from trial import *

@torch.inference_mode()
def main():
    from model_io import load_model,inputs
    from runtime import ActionLoop,adapt_infer
    from video_policy import PromptCache
    from signals import Capture
    rows=read(ROOT/'INPUTS.json');bank=read(ROOT/'SCHEDULES.json')
    pending=[s for s in rows if not checked(ROOT/'collected'/f"{s['id']:05d}")]
    if not pending:return
    out=ROOT/'jobs/main';model,meta=load_model(out)
    model.encode_prompt=PromptCache(model.encode_prompt)
    dump(out/f'RUNTIME_{os.environ.get("TRIAL_ATTEMPT","local")}.json',dict(**meta,diagnostic_only=True,sr_measured=False,deployment_latency_measured=False))
    loops={}
    for b in BUDGETS:
        loops['global36',b]=ActionLoop(model,mask=bank['global_plans'][str(b)]['mask'])
    for task in range(12):
        for b in BUDGETS:loops[task,b]=ActionLoop(model,mask=bank['tasks'][str(task)]['budgets'][str(b)]['mask'])
    gated=set()
    for s in pending:
        folder=ROOT/'collected'/f"{s['id']:05d}";folder.mkdir(parents=True,exist_ok=True)
        kw=inputs(s);capture=Capture(model)
        ref=adapt_infer(model,capture)(**kw)['action'].float().numpy().copy();args=capture.args
        archive=INDICATORS/'collected/world/test'/f"{s['id']:05d}"
        receipt=read(archive/'COMPLETE.json')
        assert receipt['input_sha256']==s['observation_sha256']
        for n,h in receipt['files'].items():assert sha(archive/n)==h
        with np.load(archive/'arrays.npz') as a:
            np.testing.assert_array_equal(ref,a['reference'])
            old_actions=a['normal_actions'].copy()
        gates=['Full exact vs archived same input/noise']
        anchor=s['episode_index'] not in gated
        if anchor:
            np.testing.assert_array_equal(ref,model.infer_action(**kw)['action'].float().numpy())
            gates.append('Full exact vs native upstream')
        results={}
        for b in BUDGETS:
            j=(0,25,40,50,60,65,70,75).index(b)
            g=loops['global36',b](*args)[0].float().cpu().numpy().copy()
            np.testing.assert_array_equal(g,old_actions[j])
            t=loops[s['task_index'],b](*args)[0].float().cpu().numpy().copy()
            assert g.shape==t.shape==(32,14) and np.isfinite(t).all()
            if bank['tasks'][str(s['task_index'])]['budgets'][str(b)]['changed_cells']==0:
                np.testing.assert_array_equal(g,t)
            if anchor:
                np.testing.assert_array_equal(t,loops[s['task_index'],b](*args)[0].float().cpu().numpy())
                np.testing.assert_array_equal(g,loops['global36',b](*args)[0].float().cpu().numpy())
            results[f'global_{b}']=g;results[f'task_{b}']=t
        gates.extend(['All global budget outputs exact vs archive','Same masks imply identical actions'])
        if anchor:gates.append('Repeated task and global-task-global cache reset parity')
        save_npz(folder/'arrays.npz',reference=ref,**results)
        dump(folder/'STATE.json',dict(input=s,gates=gates,schedules_sha256=sha(ROOT/'SCHEDULES.json')))
        seal(folder,['arrays.npz','STATE.json'],input_sha256=s['observation_sha256'])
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
