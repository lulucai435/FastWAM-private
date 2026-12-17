"""CPU-only input preprocessing using the existing FastWAM LeRobot pipeline."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from fastwam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
from fastwam.datasets.lerobot.lerobot.lerobot_dataset import MultiLeRobotDataset
from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
from fastwam.utils import misc

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent/'action_residual_acs_20261019_v1'
EPISODES = ()


class SelectedMultiDataset(MultiLeRobotDataset):
    def __init__(self, *args, episodes=None, **kwargs):
        assert episodes is not None and len(episodes)==1
        super().__init__(*args,episodes={name:list(EPISODES) for name in episodes},**kwargs)


class SelectedBaseDataset(BaseLerobotDataset):
    multi_dataset_cls = SelectedMultiDataset


class SelectedRobotVideoDataset(RobotVideoDataset):
    base_dataset_cls = SelectedBaseDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split',choices=('calibration','validation'))
    args = parser.parse_args()
    global EPISODES
    cohort = json.loads((ROOT/'COHORT.json').read_text())
    records = [r for r in cohort['episodes'] if r['split']==args.split]
    EPISODES = tuple(sorted(r['episode_index'] for r in records))
    out = ROOT/'inputs'/args.split
    out.mkdir(parents=True,exist_ok=True)
    if (out/'INPUTS.json').exists():
        return
    misc.register_work_dir(out)
    with initialize_config_dir(config_dir=str(BASE/'source/configs'),version_base='1.3'):
        cfg = compose(config_name='sim_robotwin',overrides=['task=robotwin_uncond_3cam_384_release_1e-4'])
    dc = OmegaConf.create(OmegaConf.to_container(cfg.data.train,resolve=True))
    dc._target_ = '__main__.SelectedRobotVideoDataset'
    dc.dataset_dirs = [cohort['dataset']]
    dc.pretrained_norm_stats = json.loads((BASE/'BASE_EXECUTION_MANIFEST.json').read_text())['assets']['robotwin']['stats']
    dc.val_set_proportion = 0.
    dc.is_training_set = False
    dataset = instantiate(dc,use_text_embed_cache=False)
    decoded = []
    for row in records:
        index = row['episode_index']
        start = int(dataset.lerobot_dataset.episode_data_index['from'][EPISODES.index(index)])
        for frame in row['frames']:
            sample = dataset._get(start+frame)
            image = sample['video'][:,0].numpy().astype(np.float32)[None]
            proprio = sample['proprio'][0].numpy().astype(np.float32)[None]
            assert image.shape==(1,3,384,320) and proprio.shape==(1,14)
            noise = torch.randn((1,32,14),generator=torch.Generator().manual_seed(42)).numpy()
            path = out/f'ep{index:06d}_f{frame:04d}.npz'
            np.savez_compressed(path,input_image=image,proprio=proprio,initial_noise=noise,prompt=np.asarray(sample['prompt']))
            decoded.append(dict(task=row['task'],episode_index=index,frame_index=frame,split=args.split,
                                file=str(path),observation_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print('DECODED',args.split,row['task'],index,len(decoded),flush=True)
    temp = out/'INPUTS.tmp'
    temp.write_text(json.dumps(decoded,indent=2)+'\n')
    temp.replace(out/'INPUTS.json')


if __name__ == '__main__':
    main()
