"""Same-layer action/current-world compatibility after the first budget fork."""
import inspect
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from rescue_common import ROOT,read,write,sha
from legacy_features import load_inputs,array,Capture
from model_io import load_model
from legacy_runtime import adapt_infer
from validation_runtime import ValidationSegments
from video_policy import PromptCache
from compatibility_probe import CompatibilityProbe

PREVIOUS=ROOT.parent/'rescue_signal_equal_dose_probe_20261113_v1'


def cpu_array(x):
    # Preserve readout float64 diagnostics; bf16 values are exactly representable
    # in float32, which numpy supports.
    x=x.detach()
    if x.dtype==torch.bfloat16:x=x.float()
    return x.cpu().numpy().copy()


def save(p,data):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**data)
    tmp.replace(p)


@torch.inference_mode()
def main():
    out=ROOT/'features';out.mkdir(exist_ok=True)
    rows=read(ROOT/'STATES.json')['rows'];sources=read(ROOT/'SOURCE_FEATURES.json')['files']
    model,meta=load_model(out);model.encode_prompt=PromptCache(model.encode_prompt)
    segments=ValidationSegments(model,compiled=False);capture=Capture();infer=adapt_infer(model,capture)
    schedules={a['calls']:a for a in read(ROOT/'SCHEDULES.json')['arms']}
    probe=CompatibilityProbe(model,schedules=schedules,image_size=(384,320))
    modules={}
    for obj in [model,model.mot,model.video_expert,model.action_expert]:
        p=Path(inspect.getfile(type(obj))).resolve();modules[str(p)]=sha(p)
    write(out/'RUNTIME.json',dict(**meta,compatibility_probe=probe.metadata,runtime_source_modules=modules,
          scope='Fixed 12 history-valid development states; same-layer QK contrast; no full suffix or simulator'))
    receipts={};started=time.monotonic()
    for index,row in enumerate(rows):
        assert row['previous'] is not None
        folder=out/row['state_id'];folder.mkdir(exist_ok=True)
        kw,_,_,_=load_inputs(row['previous']);torch.cuda.synchronize();begin=time.perf_counter()
        infer(**kw);pa=list(capture.args)
        old_keys=list(pa[3]);old_keys[0]=old_keys[0].clone();pa[3]=tuple(old_keys);pa[5]=pa[5].clone()
        torch.cuda.synchronize();history_ms=(time.perf_counter()-begin)*1000
        kw,_,_,_=load_inputs(row['current']);infer(**kw);args=capture.args
        native=model.mot._apply_expert_post_block_tensor;count=[0]
        def counted(*a,**k):
            count[0]+=1
            return native(*a,**k)
        model.mot._apply_expert_post_block_tensor=counted
        try:
            state=segments.main_prefix(*args);assert count[0]==33,count[0]
            watched=(state[0],state[1],args[5],*state[6],args[3][0],pa[3][0],pa[5])
            before=tuple(v.clone() for v in watched)
            torch.cuda.synchronize();begin=time.perf_counter()
            result=probe(state,args,previous_args=pa)
            torch.cuda.synchronize();probe_ms=(time.perf_counter()-begin)*1000
            measured_extra=count[0]-33
            assert measured_extra==2==result['metadata']['actual_extra_postblock_calls'],(measured_extra,result['metadata'])
            assert all(torch.equal(x,y) for x,y in zip(watched,before)),'Probe mutated native input/cache'
        finally:model.mot._apply_expert_post_block_tensor=native
        features=result['features'];metadata=result['metadata']
        assert all(torch.is_tensor(v) and torch.isfinite(v).all() for v in features.values())
        assert metadata['identity_exact'] and metadata['swap_exact'],metadata
        save(folder/'FEATURES.npz',{k:cpu_array(v) for k,v in features.items()})
        write(folder/'METADATA.json',metadata)
        old=PREVIOUS/'features'/row['state_id']/'FEATURES.npz';assert sha(old)==sources[str(old)]
        comparison={}
        with np.load(old) as prior:
            for budget in (97,165):
                delta=array(features[f'baseline_clean{budget}_tokens'])-prior[f'baseline_clean{budget}_tokens']
                comparison[str(budget)]=dict(max_abs=float(np.abs(delta).max()),rmse=float(np.sqrt(np.mean(delta**2))))
                assert comparison[str(budget)]['max_abs']<=.02,(row['state_id'],budget,comparison)
        write(folder/'COMPLETE.json',dict(state_id=row['state_id'],features_sha256=sha(folder/'FEATURES.npz'),
              metadata_sha256=sha(folder/'METADATA.json'),actual_common_prefix_calls=33,
              actual_extra_postblock_calls=measured_extra,probe_wall_ms=probe_ms,offline_history_prefill_ms=history_ms,
              input_unchanged=True,identity_exact=True,swap_exact=True,previous_native_comparison=comparison,
              history_source_path=row['previous']['path'],no_full_suffix_executed=True))
        receipts[str(folder/'COMPLETE.json')]=sha(folder/'COMPLETE.json')
        write(ROOT/'jobs/PROGRESS.json',dict(completed=index+1,total=len(rows),state=row['state_id'],elapsed_s=round(time.monotonic()-started)))
        print('COMPATIBILITY_STATE',index+1,len(rows),row['state_id'],'extra_postblocks',measured_extra,'probe_ms',round(probe_ms,3),flush=True)
        del pa,old_keys,state,args,watched,before,result,features
    write(out/'COMPLETE.json',dict(states=len(rows),receipts=receipts,labels_used_by_collector=False,
         input_selection_was_outcome_informed=True,calibration='Identical-world exact zero; world swap exact sign reversal; inputs unchanged; fp64 readout diagnostic preserved'))


if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(ROOT/'jobs/FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
