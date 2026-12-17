"""Local visual-content interventions at the actual first budget fork."""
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
from intervention_probe import InterventionProbe

SPATIAL=ROOT.parent/'rescue_signal_spatial_probe_20261113_v1'
BRANCH=ROOT.parent/'rescue_signal_branch_probe_20261113_v1'


def save(p,data):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**data)
    tmp.replace(p)


@torch.inference_mode()
def main():
    out=ROOT/'features';out.mkdir(exist_ok=True)
    rows=read(ROOT/'STATES.json')['rows'];source=read(ROOT/'SOURCE_FEATURES.json')['files']
    maps={}
    for row in rows:
        p=SPATIAL/'features'/row['state_id']/'FEATURES.npz'
        assert sha(p)==source[str(p)],p
        with np.load(p) as f:maps[row['state_id']]={k:f[k].copy() for k in ('attention_mean_map','novelty_map')}
    fixed=np.mean(np.stack([v['attention_mean_map'] for v in maps.values()]),axis=0)
    save(out/'FIXED_ATTENTION_CONTROL.npz',dict(attention=fixed))
    model,meta=load_model(out);model.encode_prompt=PromptCache(model.encode_prompt)
    segments=ValidationSegments(model,compiled=False);capture=Capture();infer=adapt_infer(model,capture)
    schedules={a['calls']:a for a in read(ROOT/'SCHEDULES.json')['arms']}
    probe=InterventionProbe(model,schedules=schedules,seed=20261113,random_controls=3)
    sources={}
    for obj in [model,model.mot,model.video_expert,model.action_expert]:
        p=Path(inspect.getfile(type(obj))).resolve();sources[str(p)]=sha(p)
    write(out/'RUNTIME.json',dict(**meta,intervention_probe=probe.metadata,runtime_source_modules=sources,
          fixed_attention='Outcome-free 12-state development mean; diagnostic positional control, not an online feature',
          scope='Early third-denoise content interventions; no full suffix or simulator'))
    receipts={};started=time.monotonic()
    for index,row in enumerate(rows):
        folder=out/row['state_id'];folder.mkdir(exist_ok=True)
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
            m=maps[row['state_id']]
            spatial_maps={
                'attention':torch.as_tensor(m['attention_mean_map'],device='cuda'),
                'novelty':torch.as_tensor(m['novelty_map'],device='cuda'),
                'fixed_attention':torch.as_tensor(fixed,device='cuda')}
            torch.cuda.synchronize();begin=time.perf_counter()
            result=probe(state,args,spatial_maps=spatial_maps)
            torch.cuda.synchronize();probe_ms=(time.perf_counter()-begin)*1000
            measured_extra=count[0]-33
            assert measured_extra==result['metadata']['actual_extra_postblock_calls'],(measured_extra,result['metadata'])
            assert all(torch.equal(x,y) for x,y in zip(watched,before)),'Probe mutated native input/cache'
        finally:model.mot._apply_expert_post_block_tensor=native
        features=result['features'];metadata=result['metadata']
        assert all(torch.is_tensor(v) and torch.isfinite(v).all() for v in features.values())
        assert all(metadata['noop_exact_by_budget'].values()),metadata['noop_exact_by_budget']
        assert metadata['current_attention_reference_allclose'],metadata
        save(folder/'FEATURES.npz',{k:array(v) for k,v in features.items()})
        write(folder/'METADATA.json',metadata)
        # Compare only the earlier recorded third-step native predictions.
        # These are not complete 97/165 actions and never supply outcome labels.
        old=BRANCH/'features'/row['state_id']/'FEATURES.npz';assert sha(old)==source[str(old)]
        comparison={}
        with np.load(old) as prior:
            for budget in (97,165):
                delta=array(features[f'baseline_clean{budget}_tokens'])-prior[f'branch_clean{budget}_tokens']
                comparison[str(budget)]=dict(max_abs=float(np.abs(delta).max()),rmse=float(np.sqrt(np.mean(delta**2))))
                assert comparison[str(budget)]['max_abs']<=.02,(row['state_id'],budget,comparison)
        write(folder/'COMPLETE.json',dict(state_id=row['state_id'],features_sha256=sha(folder/'FEATURES.npz'),
              metadata_sha256=sha(folder/'METADATA.json'),actual_common_prefix_calls=33,
              actual_extra_postblock_calls=measured_extra,probe_wall_ms=probe_ms,
              input_unchanged=True,noop_exact=True,source_attention_verified=True,
              previous_device_native_comparison=comparison,no_full_suffix_executed=True))
        receipts[str(folder/'COMPLETE.json')]=sha(folder/'COMPLETE.json')
        write(ROOT/'jobs/PROGRESS.json',dict(completed=index+1,total=len(rows),state=row['state_id'],elapsed_s=round(time.monotonic()-started)))
        print('INTERVENTION_STATE',index+1,len(rows),row['state_id'],'extra_postblocks',measured_extra,'probe_ms',round(probe_ms,3),flush=True)
    write(out/'COMPLETE.json',dict(states=len(rows),receipts=receipts,labels_used_by_collector=False,
         input_selection_was_outcome_informed=True,calibration='Same-value no-op exact on every state; original K/V/mask/cache unchanged'))


if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(ROOT/'jobs/FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
