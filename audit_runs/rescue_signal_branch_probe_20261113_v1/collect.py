"""Measure the actual first budget fork, rather than extrapolating layer drift."""
import time
import traceback
import numpy as np
import torch
from rescue_common import ROOT,read,write,sha
from legacy_features import load_inputs,array,Capture
from model_io import load_model
from legacy_runtime import adapt_infer
from validation_runtime import ValidationSegments
from video_policy import PromptCache
from branch_probe import BranchProbe

PARENT=ROOT.parent/'rescue_signal_search_20261113_v1'


def save(p,data):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**data)
    tmp.replace(p)


@torch.inference_mode()
def main():
    out=ROOT/'features';out.mkdir(exist_ok=True)
    rows=read(ROOT/'STATES.json')['rows']
    model,meta=load_model(out);model.encode_prompt=PromptCache(model.encode_prompt)
    segments=ValidationSegments(model,compiled=False)
    capture=Capture();infer=adapt_infer(model,capture)
    schedules={a['calls']:a for a in read(ROOT/'SCHEDULES.json')['arms']}
    probe=BranchProbe(model,schedules=schedules)
    original={b:segments.suffix(schedules[b]['mask']) for b in (97,165)}
    write(out/'RUNTIME.json',dict(**meta,branch_probe_metadata=probe.metadata,
          purpose='Exploratory actual early budget fork; no simulator trials and no claimed deployment latency'))
    receipts={};started=time.monotonic();reference_checked=False
    for index,row in enumerate(rows):
        folder=out/row['state_id'];folder.mkdir(exist_ok=True)
        old=PARENT/'features'/row['state_id']
        old_receipt=read(old/'COMPLETE.json')
        assert sha(old/'FEATURES.npz')==old_receipt['features_sha256']
        with np.load(old/'FEATURES.npz') as f:data={k:f[k].copy() for k in f}
        kw,_,_,recorded=load_inputs(row['current'])
        infer(**kw);args=capture.args
        native=model.mot._apply_expert_post_block_tensor;count=[0]
        def counted(*a,**k):
            count[0]+=1
            return native(*a,**k)
        model.mot._apply_expert_post_block_tensor=counted
        try:
            state=segments.main_prefix(*args);prefix_calls=count[0]
            assert prefix_calls==33,prefix_calls
            torch.cuda.synchronize();begin=time.perf_counter()
            result=probe(state,args)
            torch.cuda.synchronize();probe_ms=(time.perf_counter()-begin)*1000
            actual_extra=count[0]-prefix_calls
            assert actual_extra==2,actual_extra
        finally:model.mot._apply_expert_post_block_tensor=native
        tensors=result['features']
        assert all(torch.is_tensor(x) and torch.isfinite(x).all() for x in tensors.values())
        data.update({f'branch_{k}':array(v) for k,v in tensors.items()})
        save(folder/'FEATURES.npz',data)
        write(folder/'FEATURES_SAVED.json',dict(state_id=row['state_id'],features_sha256=sha(folder/'FEATURES.npz'),
              saved_before_current_suffix=True,baseline_features_path=str(old/'FEATURES.npz'),
              baseline_features_sha256=old_receipt['features_sha256'],history_valid=row['previous'] is not None,
              prefix_fresh_calls=prefix_calls,extra_probe_fresh_calls=actual_extra,
              actual_probe_total_fresh_calls=35,selected_budget_extra_fresh_if_branch_reused=1,
              offline_probe_wall_ms=probe_ms,probe_metadata=probe.metadata))
        actions={b:probe.continue_to_end(result['states'][b],b,args).clone() for b in (97,165)}
        gate={}
        if not reference_checked:
            for b in (97,165):
                ref=original[b](state[:7],*args[1:])
                err=actions[b].float()-ref.float()
                gate[str(b)]=dict(max_abs=float(err.abs().max()),rmse=float(err.square().mean().sqrt()),exact=bool(torch.equal(actions[b],ref)))
                assert torch.equal(actions[b],ref),('Branch continuation must exactly match original eager suffix',b,gate[str(b)])
            write(out/'BRANCH_CONTINUATION_GATE.json',dict(state_id=row['state_id'],budgets=gate,actual_prefix_calls=33,actual_extra_branch_calls=2))
            reference_checked=True
        a={b:array(v[0]) for b,v in actions.items()}
        err=a[97]-recorded;rmse=float(np.sqrt(np.mean(err**2)));maximum=float(np.abs(err).max())
        assert rmse<=.02 and maximum<=.25,(row['state_id'],rmse,maximum)
        save(folder/'DIAGNOSTIC.npz',dict(action97=a[97],action165=a[165],recorded_action97=recorded))
        write(folder/'COMPLETE.json',dict(state_id=row['state_id'],snapshot_sha256=sha(ROOT/'SNAPSHOT.json'),
              features_sha256=sha(folder/'FEATURES.npz'),diagnostic_sha256=sha(folder/'DIAGNOSTIC.npz'),
              replay_rmse=rmse,replay_max_abs=maximum,eager_numeric_gate=True,
              actual_prefix_calls=33,actual_extra_branch_calls=2,online_selected_calls_if_reused={'97':98,'165':166}))
        receipts[str(folder/'COMPLETE.json')]=sha(folder/'COMPLETE.json')
        write(ROOT/'jobs/PROGRESS.json',dict(completed=index+1,total=len(rows),state=row['state_id'],elapsed_s=round(time.monotonic()-started)))
        print('BRANCH_SIGNAL_STATE',index+1,len(rows),row['state_id'],'probe_ms',round(probe_ms,3),flush=True)
    write(out/'COMPLETE.json',dict(states=len(rows),receipts=receipts,snapshot_sha256=sha(ROOT/'SNAPSHOT.json')))


if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(ROOT/'jobs/FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
