"""Real-model controls using prior frozen observations and exact saved predictions."""
import argparse,json,os
from pathlib import Path
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from ab_runtime import ROOT,SPEC,RolloutRuntime,file_hash,tensor_hash,atomic_json
from controls import CheckedSelector,dense_snapshots,validate_real_snapshots

@torch.inference_mode()
def main(bench,output):
    output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(Path(os.environ['AB_EXECUTION_MANIFEST']).read_text())
    assets=manifest['assets'][bench]
    for path,expected in [(assets['checkpoint'],assets['checkpoint_sha']), (assets['stats'],assets['stats_sha']), (assets['prototype'],assets['prototype_sha'])]:
        assert file_hash(path)==expected,path
    for path,expected in manifest['files'].items(): assert file_hash(path)==expected,path
    source=ROOT/f'{bench}_source'
    origin=Path(assets['prototype']).parents[1]
    catalog=json.loads((origin/'INPUTS.json').read_text())['states']
    task='libero_uncond_2cam224_1e-4' if bench=='libero' else 'robotwin_uncond_3cam_384_release_1e-4'
    with initialize_config_dir(config_dir=str(source/'configs'),version_base='1.3'):
        cfg=compose(config_name=f'sim_{bench}',overrides=[f'task={task}',f'ckpt={assets["checkpoint"]}',
            f'EVALUATION.dataset_stats_path={assets["stats"]}', f'EVALUATION.output_dir={output}',
            'EVALUATION.action_horizon=32','EVALUATION.num_inference_steps=10',
            'EVALUATION.sigma_shift=5.0','EVALUATION.compile_action_infer=false',
            f'EVALUATION.ab_prototype_path={assets["prototype"]}'])
    torch.backends.cuda.matmul.allow_tf32=False
    model=instantiate(cfg.model,model_dtype=torch.bfloat16,device='cuda')
    model.load_checkpoint(assets['checkpoint']);model=model.to('cuda').eval()
    processor=instantiate(cfg.data.train.processor).eval()
    from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(assets['stats']))
    def inputs(state):
        assert file_hash(state['file'])==state['observation_sha256']
        with np.load(state['file'],allow_pickle=False) as raw:
            if bench=='libero':
                import eval_libero_single as ev
                images={k.removeprefix('image_'):raw[k].copy() for k in raw.files if k.startswith('image_')}
                h,w=map(int,cfg.data.train.video_size)
                image=ev._images_to_model_input(images,cfg,processor,w,h,'cuda',model.torch_dtype)
                proprio=torch.from_numpy(raw['normalized_proprio'].copy())
                noise=torch.tensor(state['expected']['initial_noise'],dtype=torch.float32)
                prompt=ev.DEFAULT_PROMPT.format(task=state['instruction'])
            else:
                image=torch.from_numpy(raw['input_image'].copy()).to('cuda',model.torch_dtype)
                proprio=torch.from_numpy(raw['proprio'].copy()).to('cuda',model.torch_dtype)
                noise=torch.from_numpy(raw['initial_noise'].copy());prompt=str(raw['prompt'].item())
        return dict(prompt=prompt,input_image=image,proprio=proprio,initial_noise=noise,seed=None,
                    action_horizon=32,num_inference_steps=10,sigma_shift=5.,rand_device='cpu',tiled=False,
                    compile_action_infer=False,return_sampling_metadata=True)
    rows=[]
    def check(actual,reference,label):
        delta=actual.detach().cpu().float().numpy().astype(np.float64)-np.asarray(reference,np.float64)
        record={'label':label,'rmse':float(np.sqrt(np.mean(delta**2))),'max_abs':float(np.abs(delta).max())}
        rows.append(record);assert record['rmse']<=1e-5 and record['max_abs']<=1e-4,record
    state=catalog[3]; kw=inputs(state)
    with dense_snapshots(model) as trace:
        plain=model.infer_action(**kw)['action']
    assert trace['calls']==300 and len(trace['shapes'])==30
    full=CheckedSelector(mode='full',keep=SPEC[bench][2][0],num_heads=24)
    model.mot._ab_selector=full
    try: null=model.infer_action(**kw)['action'];full.validate_complete()
    finally:model.mot._ab_selector=None
    check(null,plain.cpu().float().numpy(),'full_selector_vs_plain')
    runtime=RolloutRuntime(model,cfg.EVALUATION,bench)
    check(model.infer_action(**kw)['action'],plain.cpu().float().numpy(),'runtime_full_vs_plain')
    from fastwam.models.wan22.ab_select import load_prototypes
    bank,_=load_prototypes(assets['prototype']);runtime.prototypes=bank
    for keep in SPEC[bench][2]:
        runtime.mode='B_shared';runtime.keep=keep
        runtime.method='B_shared_50' if keep==SPEC[bench][2][0] else 'B_shared_25'
        for state in (catalog[3],catalog[4],catalog[3]):
            prediction=model.infer_action(**inputs(state))['action']
            old=origin/'results_v1'
            if bench=='libero' and keep==25:
                old=Path('/data/code/FastWAM/audit_runs/ab_video_kv_pruning_keep25_20261010_v1/results_v1')
            with np.load(old/'actions_and_masks'/f'k{keep}_B_shared_s{state["id"]:03d}.npz') as saved:
                check(prediction,saved['action'],f'k{keep}_state{state["id"]}_archived_B_shared')
                assert runtime.episode_plans[-1]['mask_hash']==tensor_hash([torch.from_numpy(x) for x in saved['selected_video_indices']])
        controls=validate_real_snapshots(trace['snapshots'],bank,keep)
        atomic_json(output/f'qkv_keep{keep}.json',controls)
    atomic_json(output/'PREFLIGHT_PASSED.json',{'passed':True,'benchmark':bench,'code_sha':manifest['code_sha'],
        'prototype_sha':assets['prototype_sha'],'checks':rows,'shapes':trace['shapes'],
        'replanning':'three calls use fresh selectors (observation A, B, A), each prepared exactly once, indices match archived pilot',
        'runtime_plans':runtime.episode_plans,'checkpoint_stats_prototype_verified':True})
    print('PREFLIGHT_PASSED',bench,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--benchmark',required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();main(args.benchmark,args.output)
