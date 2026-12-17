"""Offline production joint-cache extraction from hash-pinned E16 states."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from prepare import sha,save

HERE=Path(__file__).resolve().parent
ASSETS=Path('/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets')


def packed(cache):
    # Clone to CPU before the next compiled invocation can reuse device buffers.
    out=torch.stack([torch.stack([k[0],v[0]]) for k,v in zip(cache['video_k'],cache['video_v'])]).detach().cpu().clone()
    if out.shape!=(30,2,98,3072) or out.dtype!=torch.bfloat16 or not torch.isfinite(out).all():
        raise ValueError('Malformed production KV export')
    return out


def archive(path,tensor,identity,kind,seed):
    with path.open('xb') as f:
        torch.save(dict(identity=identity,kind=kind,seed=seed,kv=tensor),f)
    restored=torch.load(path,map_location='cpu',weights_only=True)
    if not torch.equal(restored['kv'],tensor):
        raise ValueError('KV serialization is not lossless')
    return dict(file=path.name,sha256=sha(path),identity=identity,kind=kind,seed=seed)


def tensor_sha(x):
    import hashlib
    x=x.detach().cpu().contiguous()
    return hashlib.sha256(str((str(x.dtype),list(x.shape))).encode()+x.view(torch.uint8).numpy().tobytes()).hexdigest()


def verify_trace(trace):
    if trace['prefill']!=[dict(tokens=294,current_tokens=98,current_cannot_see_future=True,future_can_see_all=True)]:
        raise ValueError('Not one first-frame-causal three-slot prefill')
    if len(trace['action'])!=10 or any(
        c['key_shapes']!=[[1,98,3072]]*30 or c['value_shapes']!=[[1,98,3072]]*30 or
        c['mask_shape']!=[32,130] for c in trace['action']):
        raise ValueError('Action-DiT must consume current KV only, exactly N10')


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(8)
    import torch._inductor.config as compiler
    from torch._dynamo.utils import counters
    from audit_one_pass_future_kv import trace_calls
    from validate_future_prior_probe import CHECKPOINT_SHA256,STATS_SHA256,PRETRAINED_ASSETS
    from preflight import verify
    verify()
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert 'H100' in torch.cuda.get_device_name(0) and not compiler.emulate_precision_casts
    for name,digest in dict(PRETRAINED_ASSETS,**{'libero_uncond_2cam224.pt':CHECKPOINT_SHA256,
        'libero_uncond_2cam224_dataset_stats.json':STATS_SHA256}).items():
        assert sha(ASSETS/name)==digest,name
    catalog=json.loads((HERE/'INPUTS.json').read_text())
    source=Path(catalog['production_source'])
    args.output.mkdir(exist_ok=False)
    (args.output/'kv').mkdir()
    import hydra
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import eval_libero_single as evaluator
    with hydra.initialize_config_dir(config_dir=str(source/'configs'),version_base=None):
        cfg=hydra.compose(config_name='sim_libero',overrides=[
            'task=libero_uncond_2cam224_1e-4',f'ckpt={ASSETS}/libero_uncond_2cam224.pt',
            f'EVALUATION.dataset_stats_path={ASSETS}/libero_uncond_2cam224_dataset_stats.json',
            f'EVALUATION.output_dir={args.output}','seed=42','mixed_precision=bf16',
            'EVALUATION.replan_steps=16','EVALUATION.num_inference_steps=10',
            'EVALUATION.sigma_shift=5.0','EVALUATION.compile_action_infer=true',
            'EVALUATION.use_action_ensembler=false','EVALUATION.visualize_future_video=false',
            'EVALUATION.rand_device=cpu','EVALUATION.text_cfg_scale=1.0','EVALUATION.tiled=false',
            'AUDIT.enabled=false','ORACLE_DYNAMIC_N.enabled=false',
            'ADAPTIVE_INTEGRATION.enabled=false','FUTURE_PRIOR.enabled=false'])
    OmegaConf.save(cfg,args.output/'config.yaml',resolve=True)
    evaluator.set_global_seed(42,get_worker_init_fn=False)
    model=instantiate(cfg.model,model_dtype=torch.bfloat16,device='cuda')
    evaluator._load_model_checkpoint(model,str(ASSETS/'libero_uncond_2cam224.pt'))
    model=model.to('cuda').eval()
    assert model.video_expert.video_attention_mask_mode=='first_frame_causal'
    processor=instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(evaluator.load_dataset_stats_from_json(str(ASSETS/'libero_uncond_2cam224_dataset_stats.json')))
    noise={s:torch.randn((1,48,2,14,28),generator=torch.Generator().manual_seed(s)) for s in catalog['seeds']}
    runtime=dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,
        checkpoint_sha256=CHECKPOINT_SHA256,stats_sha256=STATS_SHA256,compiled=True,dtype='bfloat16',
        emulate_precision_casts=False,inputs_sha256=sha(HERE/'INPUTS.json'),
        harness_sha256=sha(HERE/'MANIFEST.json'),production_source_sha256=catalog['production_source_sha256'],
        environment_steps=0,warmup_calls=3,measured_calls_expected=1524,action_nfe_expected=15240)
    save(args.output/'runtime.json',runtime)

    def inputs(state):
        assert sha(state['file'])==state['sha256']
        with np.load(state['file'],allow_pickle=False) as d:
            images={c:d['frames_'+c][0].copy() for c in ('image','wrist_image')}
            proprio=torch.from_numpy(d['normalized_proprio'].copy())
            original=d['normalized_action'].copy()
            sampling={k:torch.from_numpy(d[k].copy()) for k in ('initial_noise','initial_flow_state','timesteps','deltas')}
            latent=torch.from_numpy(d['observation_latent'].copy())
        h,w=map(int,cfg.data.train.video_size)
        image=evaluator._images_to_model_input(images,cfg,processor,w,h,'cuda',model.torch_dtype)
        return dict(prompt=evaluator.DEFAULT_PROMPT.format(task=state['instruction']),input_image=image,
            proprio=proprio,action_horizon=32,num_inference_steps=10,sigma_shift=5,seed=42,
            rand_device='cpu',tiled=False,compile_action_infer=True,return_sampling_metadata=True,
            return_video_probe_cache=True),original,sampling,latent

    kw,*_=inputs(catalog['states'][0])
    for _ in range(3):
        result=model.infer_action(**kw,future_video_noise=noise[71]);del result
    del kw
    torch.cuda.synchronize()
    print('WARMUP_COMPLETE',flush=True)
    inventory=[]
    for state in catalog['states']:
        kw,original,expected_sampling,expected_latent=inputs(state)
        base_current=base_action=None
        row=dict(id=state['id'],key=state['key'],source_sha256=state['sha256'],
            input_image_sha256=tensor_sha(kw['input_image']),proprio_sha256=tensor_sha(kw['proprio']),
            future=[],current=None,calls=[])
        for seed in catalog['seeds'] if state['has_next'] else [71]:
            before=int(counters['stats'].get('unique_graphs',0));rng=torch.get_rng_state().clone()
            cuda_rng=torch.cuda.get_rng_state_all()
            with trace_calls(model,True) as (trace,prepared):
                result=model.infer_action(**kw,future_video_noise=noise[seed])
            verify_trace(trace)
            if int(counters['stats'].get('unique_graphs',0))!=before:
                raise ValueError('Unexpected post-warmup compilation')
            assert torch.equal(rng,torch.get_rng_state())
            assert all(torch.equal(a,b) for a,b in zip(cuda_rng,torch.cuda.get_rng_state_all()))
            assert not compiler.emulate_precision_casts
            for field,value in expected_sampling.items():
                assert torch.equal(result['sampling'][field],value),field
            assert result['sampling']['actual_nfe']==10 and result['sampling']['start_sigma']==1
            cache=result['video_probe_cache'];future=result['future_video_cache']
            assert future['sigma']==1 and future['timestep']==1000 and future['tokens_per_frame']==98
            assert [s['native_slot'] for s in future['slots']]==[1,2]
            assert torch.equal(future['input_noise'].cpu(),noise[seed].to(torch.bfloat16))
            # Verify saved-state preprocessing at the latent boundary, not only file identity.
            assert torch.equal(cache['first_frame_latents'].float().cpu(),expected_latent)
            current=packed(cache)
            conditioning=tensor_sha(cache['context'])
            if base_current is None:
                base_current=current;base_action=result['action'].clone();base_conditioning=conditioning
                row['conditioning_sha256']=conditioning
                row['replayed_action']=base_action.tolist()
                row['historical_action_rmse']=float(np.sqrt(np.mean((base_action.numpy().astype(np.float64)-original)**2)))
                if state['has_previous']:
                    row['current']=archive(args.output/'kv'/f"state{state['id']:04d}_current.pt",current,state['key'],'current',71)
            else:
                assert torch.equal(base_current,current),'Current KV depends on future-noise seed'
                assert torch.equal(base_action,result['action']),'Action depends on future-noise seed'
                assert conditioning==base_conditioning
            if state['has_next']:
                row['future'].append(archive(args.output/'kv'/f"state{state['id']:04d}_future_seed{seed}.pt",
                    packed(future['slots'][0]),state['key'],'future1',seed))
            row['calls'].append(dict(seed=seed,trace=trace,compile_graphs_delta=0,
                global_cpu_rng_unchanged=True,global_cuda_rng_unchanged=True,
                current_kv_equal_seed71=True,action_equal_seed71=True,
                noise_sha256=tensor_sha(future['input_noise']),latent_equal_original=True))
            del result,prepared,current
        save(args.output/f"state{state['id']:04d}.json",row)
        inventory.append(dict(file=f"state{state['id']:04d}.json",sha256=sha(args.output/f"state{state['id']:04d}.json")))
        save(args.output/'PROGRESS.json',inventory)
        print('STATE_COMPLETE',state['id'],state['key'],len(row['calls']),flush=True)
        del kw,base_current,base_action
    assert len(inventory)==408
    save(args.output/'EXTRACTION_COMPLETE.json',dict(states=inventory,runtime_sha256=sha(args.output/'runtime.json')))


if __name__=='__main__':
    main()
