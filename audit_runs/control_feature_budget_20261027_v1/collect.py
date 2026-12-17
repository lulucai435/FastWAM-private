"""Same-input cache counterfactuals, kept separate from deployment/SR results."""
import argparse
import numpy as np
import torch
from experiment import *
from observations import Observer

@torch.inference_mode()
def main(group):
    from model_io import load_model,inputs
    from runtime import ActionLoop,adapt_infer
    from video_policy import PromptCache
    rows=records(group)
    if group=='test':assert checked(ROOT/'fit'),'Freeze selection before collecting new test activations'
    pending=[s for s in rows if not checked(state_dir(group,s['id']))]
    out=ROOT/'collected'/group;out.mkdir(parents=True,exist_ok=True)
    if not pending:
        if not checked(out):seal(out,['RUNTIME.json'],states=len(rows),state_receipts={str(state_dir(group,s['id'])/'COMPLETE.json'):sha(state_dir(group,s['id'])/'COMPLETE.json') for s in rows})
        return
    model,meta=load_model(out);model.encode_prompt=PromptCache(model.encode_prompt)
    plans=read(DYNAMIC/'SCHEDULES.json')['budgets']
    dump(out/'RUNTIME.json',dict(**meta,diagnostic_only=True,sr_measured=False))
    archived={}
    if group=='development':
        old=read(DYNAMIC/'jobs/development/inputs/INPUTS.json')
        old_index={(s['episode_index'],s['frame_index']):s['id'] for s in old}
        for b in BUDGETS:
            with np.load(DYNAMIC/f'jobs/development/budget_{b}/sweep.npz') as a:archived[b]=a['actions']
    gated=set()
    for s in pending:
        d=state_dir(group,s['id']);d.mkdir(parents=True,exist_ok=True)
        kw=inputs(s);actions=[];targets=[];base_prefix=None;base_probe=None;gates=[]
        for b in BUDGETS:
            obs=Observer();mask=None if b==0 else plans[str(b)]['mask']
            infer=adapt_infer(model,ActionLoop(model,mask=mask,observer=obs))
            a=infer(**kw)['action'].float().numpy().copy()
            assert a.shape==(32,14) and np.isfinite(a).all()
            prefix,probe=obs.features()
            assert np.isfinite(prefix).all() and np.isfinite(probe).all()
            if b==0:base_prefix=prefix;base_probe=probe
            else:
                assert np.array_equal(prefix,base_prefix),'Budget leaked into prefix representation'
                assert np.array_equal(probe,base_probe),'Budget leaked into probe'
            if (s['episode_index'],b) not in gated:
                plain=adapt_infer(model,ActionLoop(model,mask=mask))(**kw)['action'].float().numpy()
                assert np.array_equal(a,plain),('Observer changes action',s['id'],b)
                if b==0:
                    native=model.infer_action(**kw)['action'].float().numpy()
                    assert np.array_equal(a,native),'Instrumented Full differs from native eager'
                gated.add((s['episode_index'],b))
                gates.append(dict(budget=b,observer_vs_eager_max_abs=0.))
            actions.append(a);targets.append(obs.target)
        with np.load(s['file']) as inp:proprio=inp['proprio'].reshape(-1).copy()
        arrays=dict(prefix=base_prefix,probe19=base_probe,targets=np.stack(targets),
            actions=np.stack(actions),proprio=proprio,budgets=np.array(BUDGETS))
        if archived:
            ix=old_index[s['episode_index'],s['frame_index']]
            arrays['compiled_actions']=np.stack([archived[b][ix] for b in BUDGETS])
        save_npz(d/'arrays.npz',**arrays)
        dump(d/'STATE.json',dict(input=s,gates=gates,prefix_sites=[[0,l] for l in PREFIX_LAYERS],patch_site=list(PATCH_SITE)))
        seal(d,['arrays.npz','STATE.json'],input_sha256=s['observation_sha256'])
        progress=dict(stage='collect',group=group,state=s['id'],total=len(rows),task=s['task_index'],episode=s['episode_index'])
        dump(ROOT/'jobs/pilot/PROGRESS.json',progress);print('COLLECT_PROGRESS',progress,flush=True)
    seal(out,['RUNTIME.json'],states=len(rows),state_receipts={str(state_dir(group,s['id'])/'COMPLETE.json'):sha(state_dir(group,s['id'])/'COMPLETE.json') for s in rows})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=['development','test']);main(p.parse_args().group)
