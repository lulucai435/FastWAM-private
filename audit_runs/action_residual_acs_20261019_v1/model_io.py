"""Shared GPU preflight/model loader; all model math remains in the frozen source."""
import os
import subprocess
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from protocol import ROOT, read, sha, verify_code, identity


def load_model(out):
    verify_code()
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert 'H100' in torch.cuda.get_device_name(0)
    assert torch.backends.cudnn.version()==90701
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    import torch._dynamo.config as dc
    dc.cache_size_limit=64; dc.accumulated_cache_size_limit=256
    assets=read(ROOT/'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']
    for name in ['checkpoint','stats']:
        assert sha(assets[name])==assets[name+'_sha']
    with initialize_config_dir(config_dir=str(ROOT/'source/configs'),version_base='1.3'):
        cfg=compose(config_name='sim_robotwin',overrides=[
            'task=robotwin_uncond_3cam_384_release_1e-4',f'ckpt={assets["checkpoint"]}',
            f'EVALUATION.dataset_stats_path={assets["stats"]}',f'EVALUATION.output_dir={out}',
            'EVALUATION.action_horizon=32','EVALUATION.num_inference_steps=10',
            'EVALUATION.sigma_shift=5.0','EVALUATION.compile_action_infer=false'])
    (out/'CONFIG.yaml').write_text(OmegaConf.to_yaml(cfg))
    model=instantiate(cfg.model,model_dtype=torch.bfloat16,device='cuda')
    model.load_checkpoint(assets['checkpoint']); model=model.to('cuda').eval()
    assert model.mot.num_layers==len(model.action_expert.blocks)==30
    assert model.mot.num_heads==24 and model.action_expert.action_dim==14
    model.mot._ab_selector=None; model.mot._ab_query_collector=None
    ts,ds=model.infer_action_scheduler.build_inference_schedule(10,model.device,torch.bfloat16,5.)
    meta=dict(identity=identity(),gpu=torch.cuda.get_device_name(0),
        gpu_inventory=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total',
                                               '--format=csv,noheader'],text=True).strip(),
        torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        cpu_threads=torch.get_num_threads(),dtype='bfloat16',H=32,N=10,sigma_shift=5.,
        timesteps=ts.float().cpu().tolist(),deltas=ds.float().cpu().tolist(),assets=assets,
        source=read(ROOT/'source_manifest.json'),
        process_id=os.getpid(),optimization_scope='Action loop only; original upstream and scheduler',
        model_wall_scope='Full infer_action including CPU action return; no simulator, preprocessing or model loading')
    return model,meta


def inputs(state):
    assert sha(state['file'])==state['observation_sha256']
    with np.load(state['file'],allow_pickle=False) as raw:
        return dict(prompt=str(raw['prompt'].item()),
            input_image=torch.from_numpy(raw['input_image'].copy()).to('cuda',torch.bfloat16),
            proprio=torch.from_numpy(raw['proprio'].copy()).to('cuda',torch.bfloat16),
            initial_noise=torch.from_numpy(raw['initial_noise'].copy()),seed=None,
            action_horizon=32,num_inference_steps=10,sigma_shift=5.,rand_device='cpu',
            tiled=False,compile_action_infer=False)


def deviation(a,b):
    assert a.shape==b.shape==(32,14)
    d=a.float()-b.float()
    return dict(shape=[32,14],finite=bool(torch.isfinite(a).all()),
        max_abs=float(d.abs().max()),mean_abs=float(d.abs().mean()),rmse=float(d.square().mean().sqrt()))


def counters():
    from torch._dynamo.utils import counters as c
    return {str(k):dict(v) for k,v in c.items()}
