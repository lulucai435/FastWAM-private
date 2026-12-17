"""Twelve-state spatial discovery: no suffix predictions or new simulator trials."""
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
from spatial_probe import SpatialProbe,calibration


def save(p,data):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**data)
    tmp.replace(p)


@torch.inference_mode()
def main():
    out=ROOT/'features';out.mkdir(exist_ok=True)
    cpu_gate=calibration();write(out/'SYNTHETIC_CALIBRATION.json',cpu_gate)
    assert cpu_gate['passed'],cpu_gate
    rows=read(ROOT/'STATES.json')['rows']
    model,meta=load_model(out);model.encode_prompt=PromptCache(model.encode_prompt)
    segments=ValidationSegments(model,compiled=False)
    capture=Capture();infer=adapt_infer(model,capture)
    probe=SpatialProbe(model,image_size=(384,320),seed=20261113,permutations=32)
    runtime_sources={}
    for obj in [model,model.mot,model.video_expert,model.action_expert]:
        p=Path(inspect.getfile(type(obj))).resolve();runtime_sources[str(p)]=sha(p)
    write(out/'RUNTIME.json',dict(**meta,spatial_probe=probe.metadata,runtime_sources=runtime_sources,
          purpose='Exploratory spatial mechanism; no full suffix and no simulator'))
    receipts={};gates=[];started=time.monotonic()
    for index,row in enumerate(rows):
        assert row['previous'] is not None
        folder=out/row['state_id'];folder.mkdir(exist_ok=True)
        kw,_,_,_=load_inputs(row['previous']);begin=time.perf_counter()
        infer(**kw);previous_args=list(capture.args)
        old_values=list(previous_args[4]);old_values[0]=old_values[0].clone();previous_args[4]=tuple(old_values)
        torch.cuda.synchronize();history_ms=(time.perf_counter()-begin)*1000
        kw,_,_,_=load_inputs(row['current']);infer(**kw);args=capture.args
        native=model.mot._apply_expert_post_block_tensor;count=[0]
        def counted(*a,**k):
            count[0]+=1
            return native(*a,**k)
        model.mot._apply_expert_post_block_tensor=counted
        try:
            state=segments.main_prefix(*args);assert count[0]==33,count[0]
            watched=(state[0],state[1],state[7][4],args[4][0],args[3][2],previous_args[4][0])
            before=tuple(x.clone() for x in watched)
            torch.cuda.synchronize();begin=time.perf_counter()
            features=probe(state,args,previous_args=previous_args)
            torch.cuda.synchronize();probe_ms=(time.perf_counter()-begin)*1000
            identity=probe(state,args,previous_state=state,previous_args=args)
            assert count[0]==33,('Unexpected full fresh action blocks',count[0])
            assert all(torch.equal(x,y) for x,y in zip(watched,before)),'Probe mutated input'
        finally:model.mot._apply_expert_post_block_tensor=native
        valid=identity['valid_map'].bool()
        assert bool(valid.any()),'No valid same-image patches'
        identity_error=float(identity['novelty_map'][valid].abs().max())
        # Invalid patches are retained explicitly; they are not called events.
        identity_shift=float(identity['displacement_map'].abs().max())
        assert identity_error<=1e-5 and identity_shift==0.,(identity_error,identity_shift)
        assert all(torch.is_tensor(x) and torch.isfinite(x).all() for x in features.values())
        save(folder/'FEATURES.npz',{k:array(v) for k,v in features.items()})
        gate=dict(state_id=row['state_id'],same_image_novelty_max=identity_error,
             same_image_displacement_max=identity_shift,input_unchanged=True,actual_fresh_blocks=33,
             probe_extra_full_blocks=0,probe_wall_ms=probe_ms,offline_previous_prefill_ms=history_ms,
             metadata=probe.metadata)
        write(folder/'CALIBRATION.json',gate);gates.append(gate)
        write(folder/'COMPLETE.json',dict(state_id=row['state_id'],features_sha256=sha(folder/'FEATURES.npz'),
              calibration_sha256=sha(folder/'CALIBRATION.json'),no_current_suffix_executed=True))
        receipts[str(folder/'COMPLETE.json')]=sha(folder/'COMPLETE.json')
        write(ROOT/'jobs/PROGRESS.json',dict(completed=index+1,total=len(rows),state=row['state_id'],elapsed_s=round(time.monotonic()-started)))
        print('SPATIAL_STATE',index+1,len(rows),row['state_id'],'probe_ms',round(probe_ms,3),flush=True)
        del previous_args,old_values,state,args,watched,before,features,identity
    write(out/'SPATIAL_CALIBRATION.json',dict(passed=True,states=len(rows),gates=gates,synthetic=cpu_gate,
         labels_used_by_collector=False,selection_was_outcome_informed=True))
    write(out/'COMPLETE.json',dict(states=len(rows),receipts=receipts))


if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(ROOT/'jobs/FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
