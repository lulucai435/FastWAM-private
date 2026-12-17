"""Equal-dose, fixed-region interventions; no new region/label selection."""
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
from equal_dose_probe import EqualDoseProbe

PREVIOUS=ROOT.parent/'rescue_signal_intervention_probe_20261113_v1'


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
    probe=EqualDoseProbe(model,schedules=schedules,search_steps=16)
    modules={}
    for obj in [model,model.mot,model.video_expert,model.action_expert]:
        p=Path(inspect.getfile(type(obj))).resolve();modules[str(p)]=sha(p)
    write(out/'RUNTIME.json',dict(**meta,equal_dose_probe=probe.metadata,runtime_source_modules=modules,
          scope='Fixed 12 development states and fixed old ROIs; measured native-bf16 dose matching; no full suffix or simulator'))
    receipts={};started=time.monotonic()
    for index,row in enumerate(rows):
        folder=out/row['state_id'];folder.mkdir(exist_ok=True)
        old=PREVIOUS/'features'/row['state_id']
        for name in ['METADATA.json','FEATURES.npz','COMPLETE.json']:
            assert sha(old/name)==sources[str(old/name)]
        old_metadata=read(old/'METADATA.json');regions=old_metadata['region_details']
        kw,_,_,_=load_inputs(row['current']);infer(**kw);args=capture.args
        native=model.mot._apply_expert_post_block_tensor;count=[0]
        def counted(*a,**k):
            count[0]+=1
            return native(*a,**k)
        model.mot._apply_expert_post_block_tensor=counted
        try:
            state=segments.main_prefix(*args);assert count[0]==33,count[0]
            watched=(state[0],state[1],args[5],*state[6],args[3][7],args[3][29],args[4][7],args[4][29])
            before=tuple(v.clone() for v in watched)
            torch.cuda.synchronize();begin=time.perf_counter()
            result=probe(state,args,regions=regions)
            torch.cuda.synchronize();probe_ms=(time.perf_counter()-begin)*1000
            measured_extra=count[0]-33
            assert measured_extra==result['metadata']['actual_extra_postblock_calls'],(measured_extra,result['metadata'])
            assert all(torch.equal(x,y) for x,y in zip(watched,before)),'Probe mutated native input/cache'
        finally:model.mot._apply_expert_post_block_tensor=native
        features=result['features'];metadata=result['metadata']
        assert all(torch.is_tensor(v) and torch.isfinite(v).all() for v in features.values())
        assert all(metadata['noop_exact_by_budget'].values()),metadata
        metadata['source_region_metadata_path']=str(old/'METADATA.json')
        metadata['source_region_metadata_sha256']=sha(old/'METADATA.json')
        save(folder/'FEATURES.npz',{k:array(v) for k,v in features.items()})
        write(folder/'METADATA.json',metadata)
        comparison={}
        with np.load(old/'FEATURES.npz') as prior:
            for budget in (97,165):
                delta=array(features[f'baseline_clean{budget}_tokens'])-prior[f'baseline_clean{budget}_tokens']
                comparison[str(budget)]=dict(max_abs=float(np.abs(delta).max()),rmse=float(np.sqrt(np.mean(delta**2))))
                assert comparison[str(budget)]['max_abs']<=.02,(row['state_id'],budget,comparison)
        write(folder/'COMPLETE.json',dict(state_id=row['state_id'],features_sha256=sha(folder/'FEATURES.npz'),
              metadata_sha256=sha(folder/'METADATA.json'),actual_common_prefix_calls=33,
              actual_extra_postblock_calls=measured_extra,probe_wall_ms=probe_ms,
              input_unchanged=True,noop_exact=True,previous_native_comparison=comparison,
              fixed_regions=True,no_full_suffix_executed=True))
        receipts[str(folder/'COMPLETE.json')]=sha(folder/'COMPLETE.json')
        write(ROOT/'jobs/PROGRESS.json',dict(completed=index+1,total=len(rows),state=row['state_id'],elapsed_s=round(time.monotonic()-started)))
        print('EQUAL_DOSE_STATE',index+1,len(rows),row['state_id'],'extra_postblocks',measured_extra,'probe_ms',round(probe_ms,3),flush=True)
    write(out/'COMPLETE.json',dict(states=len(rows),receipts=receipts,labels_used_by_collector=False,
         input_selection_was_outcome_informed=True,calibration='Same-value no-op exact; inputs unchanged; actual dose errors retained, not assumed zero'))


if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(ROOT/'jobs/FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
