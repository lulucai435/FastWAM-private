"""Authorized Phase A only; no automatic Phase B or closed-loop launch."""
import argparse
import inspect
from pathlib import Path
import numpy as np
import torch
from io_utils import read,save,sha,validate_plan
from sweep_a import run_phase_a_state

HERE=Path(__file__).resolve().parent


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--plan',required=True,type=Path)
    args=parser.parse_args()
    plan=validate_plan(args.plan)
    if not plan['gpu_authorized']:
        raise PermissionError('Fresh explicit Phase A GPU authorization required')
    source=Path(plan['source'])
    output=Path(plan['output']);output.mkdir(exist_ok=False)
    (output/'states').mkdir()
    catalog=read(HERE/'INPUTS.json')
    assert catalog['states']==772 and catalog['tasks']==28
    import torch._inductor.config as compiler
    from torch._dynamo.utils import counters
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import eval_libero_single as evaluator
    from validate_future_prior_probe import CHECKPOINT_SHA256,STATS_SHA256,PRETRAINED_ASSETS
    Path(evaluator.__file__).resolve().relative_to(source)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert not compiler.emulate_precision_casts
    torch.set_num_threads(8)
    assets=Path(plan['assets'])
    for name,digest in dict(PRETRAINED_ASSETS,**{'libero_uncond_2cam224.pt':CHECKPOINT_SHA256,
        'libero_uncond_2cam224_dataset_stats.json':STATS_SHA256}).items():
        assert sha(assets/name)==digest,name
    cfg=OmegaConf.load(HERE/'collection_config.yaml')
    cfg.output_dir=str(output);cfg.EVALUATION.output_dir=str(output);cfg.FUTURE_PRIOR.enabled=False
    OmegaConf.resolve(cfg);OmegaConf.save(cfg,output/'config.yaml',resolve=True)
    evaluator.set_global_seed(42,get_worker_init_fn=False)
    model=instantiate(cfg.model,model_dtype=torch.bfloat16,device='cuda')
    Path(inspect.getfile(type(model))).resolve().relative_to(source)
    evaluator._load_model_checkpoint(model,str(assets/'libero_uncond_2cam224.pt'))
    model=model.to('cuda').eval()
    assert model.video_expert.video_attention_mask_mode=='first_frame_causal'
    processor=instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(evaluator.load_dataset_stats_from_json(
        str(assets/'libero_uncond_2cam224_dataset_stats.json')))
    save(output/'runtime.json',dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
        cuda=torch.version.cuda,compiled=True,dtype='bfloat16',phase='A',sigma_shift=5.,
        source_manifest_sha256=sha(source/'SOURCE_MANIFEST.json'),plan_sha256=sha(args.plan),
        checkpoint_sha256=CHECKPOINT_SHA256,environment_steps=0,final_allocator_training_steps=0))

    def inputs(entry):
        for which in ('current','previous'):
            assert sha(entry[which]['file'])==entry[which]['sha256']
        with np.load(entry['previous']['file'],allow_pickle=False) as a:
            previous=a['normalized_action'].copy()
        with np.load(entry['current']['file'],allow_pickle=False) as a:
            images={c:a['frames_'+c][0].copy() for c in ('image','wrist_image')}
            proprio=torch.from_numpy(a['normalized_proprio'].copy())
            epsilon=a['initial_noise'].copy()
        assert proprio.shape==(1,8)
        np.testing.assert_array_equal(previous[16:],np.asarray(entry['prior_normalized_16x7'],dtype=np.float32))
        np.testing.assert_array_equal(epsilon,torch.randn((1,32,7),generator=torch.Generator().manual_seed(42))[0].numpy())
        h,w=map(int,cfg.data.train.video_size)
        image=evaluator._images_to_model_input(images,cfg,processor,w,h,'cuda',model.torch_dtype)
        return dict(prompt=evaluator.DEFAULT_PROMPT.format(task=entry['current']['instruction']),
            input_image=image,proprio=proprio,tiled=False),previous,epsilon

    kw,_,eps=inputs(catalog['entries'][0])
    counts=dict(warmup_nfe=0,measured_nfe=0,states=0,environment_steps=0)
    for _ in range(3):
        r=model.infer_action(**kw,action_horizon=32,num_inference_steps=10,sigma_shift=5.,
            initial_noise=torch.from_numpy(eps),seed=42,rand_device='cpu',compile_action_infer=True,
            return_sampling_metadata=True)
        assert r['sampling']['actual_nfe']==10
        counts['warmup_nfe']+=10
        save(output/'COUNTS.json',counts)
    print('PHASE_A_WARMUP_COMPLETE',counts,flush=True)
    inventory=[]
    for entry in catalog['entries']:
        kw,p,e=inputs(entry)
        before=int(counters['stats'].get('unique_graphs',0))
        result=run_phase_a_state(model,kw,p,e)
        filename=f"states/state{entry['id']:05d}.npz"
        arrays={k:result[k] for k in ('executed_actions','full_positive_actions','errors',
            'initial_states','first_network_inputs','epsilon')}
        with (output/filename).open('xb') as stream:
            np.savez_compressed(stream,**arrays)
        with np.load(output/filename,allow_pickle=False) as restored:
            for key,value in arrays.items():
                np.testing.assert_array_equal(restored[key],value)
        row=dict(id=entry['id'],key=entry['key'],file=filename,sha256=sha(output/filename),
            current_sha256=entry['current']['sha256'],previous_sha256=entry['previous']['sha256'],
            sigma_star_index=result['sigma_star_index'],traces=result['traces'],observed_nfe=result['observed_nfe'],
            compile_graphs_delta=int(counters['stats'].get('unique_graphs',0))-before)
        inventory.append(row)
        counts['measured_nfe']+=result['observed_nfe'];counts['states']+=1
        save(output/'COUNTS.json',counts)
        save(output/'PROGRESS.json',dict(states=inventory,counts=counts))
        print('PHASE_A_STATE_COMPLETE',entry['id'],entry['key'],result['sigma_star_index'],flush=True)
    assert counts==dict(warmup_nfe=30,measured_nfe=77200,states=772,environment_steps=0)
    save(output/'PHASE_A_COMPLETE.json',dict(states=inventory,counts=counts,
        plan_sha256=sha(args.plan),inputs_sha256=sha(HERE/'INPUTS.json'),runtime_sha256=sha(output/'runtime.json')))
    print('PHASE_A_COMPLETE',counts,flush=True)


if __name__=='__main__':
    main()
