"""GPU collection of fixed dense references; never executes an environment."""
import argparse, csv, json, os, time
from pathlib import Path

import numpy as np
import torch

from collect_local_integration_error import collect_state, save_state
from followup_refinement_audit import load_runtime
from prepare_local_integration_error_audit import validate_frozen_inputs


class Capture:
    def __init__(self, original):self.original=original;self.saved=None;self.first_velocity=None
    def __call__(self,**kwargs):
        velocity=self.original(**kwargs)
        if self.saved is None:
            self.saved={k:([x.detach().clone() for x in value] if isinstance(value,list) else value.detach().clone()) for k,value in kwargs.items()}
            self.first_velocity=velocity[0].detach().float().cpu().numpy()
        return velocity


class FrozenField:
    def __init__(self,model,capture,noise):
        self.model=model;self.denoise=capture.original;self.saved=capture.saved;self.noise=np.asarray(noise,np.float32)
        self.first=capture.first_velocity;self.network_calls=1;self.first_reused=False
    def __call__(self,sigma,x):
        sigma=np.asarray(sigma);x=np.asarray(x,np.float32);batch=len(x)
        if not self.first_reused and batch==1 and sigma[0]==1 and np.array_equal(x[0],self.noise):
            self.first_reused=True;return self.first[None]
        device=self.model.device;dtype=self.model.torch_dtype;s=self.saved
        def expand(value):return value.expand(batch,*value.shape[1:]) if value.shape[0]==1 else value
        kwargs={'latents_action':torch.from_numpy(x).to(device=device,dtype=dtype),
                'timestep_action':torch.from_numpy((sigma*1000).astype(np.float32)).to(device=device,dtype=dtype),
                'context':expand(s['context']),'context_mask':expand(s['context_mask']),
                'video_cache_k':[expand(v) for v in s['video_cache_k']],
                'video_cache_v':[expand(v) for v in s['video_cache_v']],
                'action_attention_mask':s['action_attention_mask']}
        with torch.no_grad():result=self.denoise(**kwargs)
        self.network_calls+=1
        return result.detach().float().cpu().numpy()


def model_inputs(sample,cfg,processor,model):
    from eval_libero_single import DEFAULT_PROMPT,_images_to_model_input
    with np.load(sample['observation_file'],allow_pickle=False) as obs:
        images={name.removeprefix('image_'):obs[name].copy() for name in obs.files if name.startswith('image_')}
        proprio=torch.from_numpy(obs['normalized_proprio'].copy())
    height,width=map(int,cfg.data.train.video_size)
    image=_images_to_model_input(images,cfg,processor,width,height,'cuda',model.torch_dtype)
    noise=torch.randn((1,sample['action_horizon'],sample['action_dim']),generator=torch.Generator().manual_seed(sample['seed']),dtype=torch.float32)[0]
    return dict(prompt=DEFAULT_PROMPT.format(task=sample['task_description']),input_image=image,action_horizon=sample['action_horizon'],proprio=proprio,
                negative_prompt='',text_cfg_scale=1.,sigma_shift=sample['sigma_shift'],initial_noise=noise,seed=None,rand_device='cpu',tiled=False,
                compile_action_infer=False,return_sampling_metadata=True)


def one(sample,cfg,model,processor,out):
    kwargs=model_inputs(sample,cfg,processor,model);noise=kwargs['initial_noise'].numpy()
    original=model._denoise_action_with_video_cache;capture=Capture(original);model._denoise_action_with_video_cache=capture
    try:
        with torch.no_grad():pred=model.infer_action(**kwargs,num_inference_steps=1)
    finally:model._denoise_action_with_video_cache=original
    assert capture.saved is not None and pred['sampling']['actual_nfe']==1
    sigmas=model.infer_action_scheduler.build_inference_schedule(10,torch.device('cpu'),torch.float32,shift_override=sample['sigma_shift'])[0].numpy()/1000
    sigmas=np.r_[sigmas,0.].astype(np.float64)
    field=FrozenField(model,capture,noise);started=time.time();result=collect_state(field,noise,sigmas)
    assert field.first_reused and field.network_calls==result['field_invocations']
    result['wall_seconds']=time.time()-started
    save_state(result,out,sample)
    return {'state_id':sample['state_id'],'suite':sample['suite'],'task_id':sample['task_id'],'episode_id':sample['episode_id'],
            'field_invocations':result['field_invocations'],'logical_action_nfe':result['logical_action_nfe'],'actual_network_calls':field.network_calls,
            'estimator_extra_nfe':0,'wall_seconds':result['wall_seconds'],**result['full_convergence']}


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    manifest=json.loads(a.manifest.read_text());validate_frozen_inputs(manifest,a.output);samples=manifest['samples']
    if a.preflight:samples=[next(s for s in samples if s['suite']==suite) for suite in sorted({s['suite'] for s in samples})]
    a.output.mkdir(parents=True,exist_ok=True);cfg,model,processor=load_runtime(a.output/'runtime');rows=[]
    checkpoints={str(Path(s['checkpoint']).resolve()) for s in samples}
    if checkpoints!={str(Path(cfg.ckpt).resolve())}:
        raise ValueError(f'Loaded checkpoint does not match frozen manifest: {cfg.ckpt} vs {sorted(checkpoints)}')
    for i,sample in enumerate(samples):
        target=a.output/'states'/sample['state_id']
        if target.exists():raise FileExistsError(target)
        row=one(sample,cfg,model,processor,target);rows.append(row);print(f"LOCAL_ERROR {i+1}/{len(samples)} {row['state_id']} seconds={row['wall_seconds']:.2f}",flush=True)
    path=a.output/('preflight_runtime.csv' if a.preflight else 'runtime.csv')
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (a.output/('PREFLIGHT_COMPLETE.json' if a.preflight else 'RAW_COMPLETE.json')).write_text(json.dumps({'states':len(rows),'no_environment':True,'no_training':True,'estimator_extra_nfe':0},indent=2))
if __name__=='__main__':main()
