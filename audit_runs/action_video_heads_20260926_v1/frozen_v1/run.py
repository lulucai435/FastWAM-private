"""Finite frozen-state H32/N10 head audit. No simulator or training."""
import argparse
from pathlib import Path
import time
import numpy as np
import torch
from common import HERE, SOURCE, ASSETS, catalog, read, save, sha, verify_source
from core import diagnostic
from analyze import analyze, report


def errors(a,b):
    a,b=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    assert a.shape==b.shape==(32,7) and np.isfinite([a,b]).all()
    d=a-b
    return dict(rmse=float(np.sqrt(np.mean(d*d))),max=float(np.abs(d).max()),k4=float(np.sqrt(np.mean(d[:4]**2))))


def forbidden(*a,**kw):
    raise RuntimeError('Environment execution forbidden in this audit')


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args(); out=args.output
    assert not out.exists(), 'Use a unique output path for each attempt'
    verify_source()
    frozen=read(HERE/'MANIFEST.json')
    for row in frozen['files']: assert sha(HERE/row['path'])==row['sha256'],row['path']
    cat=read(HERE/'INPUTS.json')
    assert cat==catalog(), 'Frozen observations or catalog changed'
    from validate_future_prior_probe import CHECKPOINT_SHA256, STATS_SHA256, PRETRAINED_ASSETS
    checkpoint=ASSETS/'libero_uncond_2cam224.pt'; stats=ASSETS/'libero_uncond_2cam224_dataset_stats.json'
    assert sha(checkpoint)==CHECKPOINT_SHA256 and sha(stats)==STATS_SHA256
    for name,digest in PRETRAINED_ASSETS.items(): assert sha(ASSETS/name)==digest
    import eval_libero_single as evaluator
    evaluator.get_libero_env=evaluator.run_single_episode=forbidden
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    out.mkdir(parents=True)
    (out/'states').mkdir()
    save(out/'INPUTS.json',cat)
    with initialize_config_dir(config_dir=str(SOURCE/'configs'),version_base=None):
        cfg=compose(config_name='sim_libero',overrides=[
            'task=libero_uncond_2cam224_1e-4',f'ckpt={checkpoint}',
            f'EVALUATION.dataset_stats_path={stats}',f'EVALUATION.output_dir={out}',
            'EVALUATION.num_inference_steps=10','EVALUATION.sigma_shift=5.0',
            'EVALUATION.visualize_future_video=false','AUDIT.enabled=false','FUTURE_PRIOR.enabled=false'])
    OmegaConf.save(cfg,out/'config.yaml',resolve=True)
    evaluator.set_global_seed(42,get_worker_init_fn=False)
    model=instantiate(cfg.model,model_dtype=torch.bfloat16,device='cuda')
    evaluator._load_model_checkpoint(model,str(checkpoint)); model=model.to('cuda').eval()
    processor=instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(evaluator.load_dataset_stats_from_json(str(stats)))
    grid_config=dict(cameras=int(processor.num_output_cameras),orientation=str(cfg.data.train.get('concat_multi_camera','horizontal')))
    runtime=dict(layers=model.mot.num_layers,heads=model.mot.num_heads,head_dim=model.mot.attn_head_dim,
        action_hidden_dim=model.action_expert.hidden_dim,gpu=torch.cuda.get_device_name(0),
        gpu_memory=torch.cuda.get_device_properties(0).total_memory,torch=torch.__version__,cuda=torch.version.cuda,
        source=str(SOURCE),source_sha256=verify_source(),harness_sha256=sha(HERE/'MANIFEST.json'),
        checkpoint_sha256=CHECKPOINT_SHA256,stats_sha256=STATS_SHA256,grid_config=grid_config,
        environments=0,training_steps=0,action_calls=0,action_nfe=0,start_time=time.time(),
        dtype=str(model.torch_dtype),attention='Q_action -> [KV_video_current, KV_action]',
        tf32=False,diagnostic='eager Q/K FP32 recomputation with unchanged SDPA output')
    save(out/'runtime.json',runtime)

    def inputs(state):
        assert sha(state['file'])==state['observation_sha256']
        with np.load(state['file'],allow_pickle=False) as data:
            images={k.removeprefix('image_'):data[k].copy() for k in data.files if k.startswith('image_')}
            proprio=torch.from_numpy(data['normalized_proprio'].copy())
        h,w=map(int,cfg.data.train.video_size)
        image=evaluator._images_to_model_input(images,cfg,processor,w,h,'cuda',model.torch_dtype)
        return dict(prompt=evaluator.DEFAULT_PROMPT.format(task=state['instruction']),input_image=image,
                    proprio=proprio,action_horizon=32,num_inference_steps=10,sigma_shift=5.,seed=None,
                    initial_noise=torch.tensor(state['expected']['initial_noise'],dtype=torch.float32),
                    rand_device='cpu',tiled=False,return_sampling_metadata=True)

    def call(kw,compiled):
        result=model.infer_action(**kw,compile_action_infer=compiled)
        assert result['sampling']['actual_nfe']==10
        runtime['action_calls']+=1; runtime['action_nfe']+=10
        action=result['action'].detach().cpu().float().numpy().copy()
        sampling={k:np.asarray(v.cpu() if isinstance(v,torch.Tensor) else v).copy() for k,v in result['sampling'].items()
                  if k in ('initial_noise','initial_flow_state','timesteps','deltas')}
        del result
        return action,sampling

    # Full compiled path is called with no diagnostic hook installed.
    kw=inputs(cat['states'][0])
    for _ in range(3): call(kw,True)
    inventory=[]
    for state in cat['states']:
        kw=inputs(state)
        compiled,sampling=call(kw,True)
        repeat,_=call(kw,True)
        eager,eager_sampling=call(kw,False)
        with diagnostic(model,grid_config) as record:
            profiled,profile_sampling=call(kw,False)
        assert len(record['steps'])==10 and record['calls']==10*runtime['layers']
        for k,v in sampling.items():
            assert np.array_equal(v,eager_sampling[k]) and np.array_equal(v,profile_sampling[k]),k
            expected=np.asarray(state['expected'][k],dtype=v.dtype)
            # Saved JSON may omit the batch axis on noise/state.
            assert v.size==expected.size and np.array_equal(v.reshape(-1),expected.reshape(-1)),k
        assert np.array_equal(eager,profiled), 'Observer changed eager actions; stop and investigate'
        numerics={}
        for label,a,b in [('observer_vs_eager',profiled,eager),('eager_vs_compiled',eager,compiled),
                          ('compiled_repeat',repeat,compiled),('compiled_vs_saved',compiled,state['expected']['normalized_action'])]:
            numerics.update({label+'_'+k:v for k,v in errors(a,b).items()})
        shape=(10,runtime['layers'],runtime['heads'])
        descriptors=np.stack(record['descriptors']).reshape(*shape,32,-1)
        maps=np.stack(record['maps']).reshape(*shape,-1)
        path=out/'states'/f"{state['id']:04d}.npz"
        np.savez_compressed(path,descriptors=descriptors,maps=maps,names=record['names'],
                            compiled=compiled,eager=eager,profiled=profiled,timesteps=record['steps'])
        row=dict(id=state['id'],key=state['key'],file=str(path.relative_to(out)),sha256=sha(path),numerics=numerics)
        inventory.append(row)
        grid={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in record['grid'].items()}
        if 'grid' in runtime: assert runtime['grid']==grid
        runtime['grid']=grid
        save(out/'runtime.json',runtime)
        save(out/'PROGRESS.json',dict(phase='profile',done=len(inventory),expected=len(cat['states'])))
        if len(inventory)==1: save(out/'PREFLIGHT.json',dict(runtime=runtime,numerics=numerics,descriptor_shape=list(descriptors.shape)))
        print('HEAD_PROFILE',len(inventory),'/',len(cat['states']),state['key'],numerics,flush=True)
    save(out/'PROFILE_COMPLETE.json',dict(states=inventory,layers=runtime['layers'],heads=runtime['heads']))
    selection=analyze(out)
    selected=selection['selected']
    rows=[]
    # Held-out episode2, first and last selected states, all twelve tasks.
    intervention_states=[]
    for task in sorted({tuple(s['key'][:2]) for s in cat['states']}):
        group=[s for s in cat['states'] if tuple(s['key'][:2])==task and s['key'][2]==2]
        intervention_states.extend([group[0],group[-1]])
    assert len(intervention_states)==24
    for state in intervention_states if selected else []:
        kw=inputs(state)
        with np.load(out/'states'/f"{state['id']:04d}.npz") as data:
            baseline,compiled=data['eager'].copy(),data['compiled'].copy()
        for head in selected:
            variants=[dict(mode='sham'),dict(mode='video')]+[dict(mode='camera',camera=c) for c in range(grid_config['cameras'])]
            for variant in variants:
                spec=dict(head,**variant)
                with diagnostic(model,grid_config,intervention=spec,capture=False) as trace:
                    action,_=call(kw,False)
                assert trace['calls']==10*runtime['layers']
                rows.append(dict(state_id=state['id'],key=state['key'],intervention=spec,
                    vs_eager=errors(action,baseline),vs_compiled=errors(action,compiled),action=action.tolist()))
                save(out/'INTERVENTION_PROGRESS.json',dict(selected=selected,rows=rows))
            print('HEAD_INTERVENTION',state['key'],head,flush=True)
        save(out/'runtime.json',runtime)
    save(out/'INTERVENTIONS.json',dict(status='performed' if selected else 'skipped_no_confirmed_stable_groups',
         states=24 if selected else 0,selected=selected,rows=rows))
    report(out)
    runtime['end_time']=time.time(); save(out/'runtime.json',runtime)
    save(out/'RAW_COMPLETE.json',dict(states=len(inventory),intervention_rows=len(rows),
        scientific_verdict='pending independent evidence review',runtime_sha256=sha(out/'runtime.json')))

if __name__=='__main__': main()
