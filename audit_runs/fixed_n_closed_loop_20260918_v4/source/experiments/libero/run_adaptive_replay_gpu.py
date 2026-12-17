"""GPU runner for one offline adaptive sigma trajectory per frozen planning state."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from collect_adaptive_replay import collect_state,save_state
from followup_refinement_audit import load_runtime
from prepare_local_integration_error_audit import validate_frozen_inputs
from run_local_integration_error_gpu import Capture,FrozenField,model_inputs


def one(sample,cfg,model,processor,output):
    kwargs=model_inputs(sample,cfg,processor,model);noise=kwargs['initial_noise'].numpy()
    original=model._denoise_action_with_video_cache;capture=Capture(original)
    model._denoise_action_with_video_cache=capture
    try:
        with torch.no_grad():prediction=model.infer_action(**kwargs,num_inference_steps=1)
    finally:
        model._denoise_action_with_video_cache=original
    assert capture.saved is not None and prediction['sampling']['actual_nfe']==1
    proper10=model.infer_action_scheduler.build_inference_schedule(
        10,torch.device('cpu'),torch.float32,shift_override=sample['sigma_shift'],
    )[0].numpy()/1000
    proper10=np.r_[proper10,0.].astype(np.float64)
    field=FrozenField(model,capture,noise);started=time.time()
    result=collect_state(field,noise,proper10,capture.first_velocity)
    wall_seconds=time.time()-started
    assert field.network_calls==result['network']['total_actual_network_calls']
    save_state(result,output,sample)
    return {'state_id':sample['state_id'],'suite':sample['suite'],'task_id':sample['task_id'],
            'episode_id':sample['episode_id'],'wall_seconds':wall_seconds,
            **result['summary'],**result['network']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args();manifest=json.loads(args.manifest.read_text())
    validate_frozen_inputs(manifest,args.output);samples=manifest['samples']
    if args.preflight:
        samples=[next(sample for sample in samples if sample['suite']==suite)
                 for suite in sorted({sample['suite'] for sample in samples})]
    args.output.mkdir(parents=True,exist_ok=True);cfg,model,processor=load_runtime(args.output/'runtime')
    checkpoints={str(Path(sample['checkpoint']).resolve()) for sample in samples}
    if checkpoints!={str(Path(cfg.ckpt).resolve())}:
        raise ValueError(f'Loaded checkpoint does not match frozen manifest: {cfg.ckpt} vs {sorted(checkpoints)}')
    rows=[]
    for index,sample in enumerate(samples):
        target=args.output/'states'/sample['state_id']
        row=one(sample,cfg,model,processor,target);rows.append(row)
        print(f"ADAPTIVE_REPLAY {index+1}/{len(samples)} {row['state_id']} "
              f"nfe={row['adaptive_nfe']} seconds={row['wall_seconds']:.2f}",flush=True)
    path=args.output/('preflight_runtime.csv' if args.preflight else 'runtime.csv')
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    marker={'states':len(rows),'no_environment':True,'no_training':True,'estimator_extra_nfe':0,
            'one_complete_adaptive_trajectory_per_state':True}
    (args.output/('PREFLIGHT_COMPLETE.json' if args.preflight else 'RAW_COMPLETE.json')).write_text(
        json.dumps(marker,indent=2)+'\n')


if __name__=='__main__':main()
