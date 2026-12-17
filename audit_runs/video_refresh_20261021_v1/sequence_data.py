"""Decode a fixed sequential RoboTwin demonstration cohort using frozen preprocessing."""
import argparse
from pathlib import Path
import numpy as np
import torch
from hydra import compose,initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from fastwam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
from fastwam.datasets.lerobot.lerobot.lerobot_dataset import MultiLeRobotDataset
from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
from fastwam.utils import misc
from experiment import ROOT,BASE,read,dump,sha,seal,verify

COHORT=read(ROOT/'sequences.json')
EPISODES=tuple(sorted(x['episode_index'] for x in COHORT['episodes']))


class SelectedMultiLeRobotDataset(MultiLeRobotDataset):
    def __init__(self,*args,episodes=None,**kw):
        assert episodes is not None and len(episodes)==1
        super().__init__(*args,episodes={n:list(EPISODES) for n in episodes},**kw)


class SelectedBaseLerobotDataset(BaseLerobotDataset):
    multi_dataset_cls=SelectedMultiLeRobotDataset


class SelectedRobotVideoDataset(RobotVideoDataset):
    base_dataset_cls=SelectedBaseLerobotDataset


def run(out):
    verify(data=True);out.mkdir(parents=True,exist_ok=False);misc.register_work_dir(out)
    with initialize_config_dir(config_dir=str(BASE/'source/configs'),version_base='1.3'):
        cfg=compose(config_name='sim_robotwin',overrides=['task=robotwin_uncond_3cam_384_release_1e-4'])
    ds_cfg=OmegaConf.create(OmegaConf.to_container(cfg.data.train,resolve=True))
    ds_cfg._target_='sequence_data.SelectedRobotVideoDataset'
    ds_cfg.dataset_dirs=['/data/code/FastWAM/data/robotwin_h64_assets/extracted_dataset/robotwin2.0']
    assets=read(BASE/'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']
    ds_cfg.pretrained_norm_stats=assets['stats'];ds_cfg.val_set_proportion=0.;ds_cfg.is_training_set=False
    dataset=instantiate(ds_cfg,use_text_embed_cache=False)
    records=[];gates=[]
    for ep in COHORT['episodes']:
        episode=ep['episode_index']
        start=int(dataset.lerobot_dataset.episode_data_index['from'][EPISODES.index(episode)])
        sample=dataset._get(start+ep['frame_index'])
        with np.load(ep['file'],allow_pickle=False) as old:
            image=sample['video'][:,0].numpy();proprio=sample['proprio'][0].numpy()
            di=float(np.max(np.abs(image-old['input_image'][0])))
            dp=float(np.max(np.abs(proprio-old['proprio'][0])))
            assert di<=1e-6 and dp<=1e-6,(episode,di,dp)
            prompt=str(old['prompt'].item())
            assert sample['prompt']==prompt
        gates.append(dict(episode=episode,image_max_abs=di,proprio_max_abs=dp))
        for index,frame in enumerate(ep['frames']):
            sample=dataset._get(start+frame)
            image=sample['video'][:,0].contiguous().numpy().astype(np.float32)[None]
            proprio=sample['proprio'][0].contiguous().numpy().astype(np.float32)[None]
            assert image.shape==(1,3,384,320) and proprio.shape==(1,14)
            assert np.isfinite(image).all() and np.isfinite(proprio).all()
            seed=20261021+episode*1000+frame
            noise=torch.randn((1,32,14),generator=torch.Generator().manual_seed(seed)).numpy()
            sid=len(records);path=out/f'state_{sid:04d}.npz'
            np.savez_compressed(path,input_image=image,proprio=proprio,initial_noise=noise,prompt=np.asarray(prompt),
                recorded_action=sample['action'][:8].numpy(),episode_index=np.asarray(episode),frame_index=np.asarray(frame))
            records.append(dict(id=sid,episode_index=episode,task_index=ep['task_index'],
                frame_index=frame,sequence_index=index,episode_length=ep['episode_length'],
                file=str(path),observation_sha256=sha(path),initial_noise_seed=seed))
        print('FROZEN_EPISODE',episode,'states',len(ep['frames']),flush=True)
    assert len(records)==COHORT['states']==409
    dump(out/'inputs.json',records);dump(out/'preprocessing_checks.json',gates)
    seal(out,['inputs.json','preprocessing_checks.json']+[Path(s['file']).name for s in records],states=len(records),episodes=12)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);run(p.parse_args().out)
