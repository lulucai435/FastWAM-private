"""Decode development episodes; reuse the 409 sealed test observations."""
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from fastwam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
from fastwam.datasets.lerobot.lerobot.lerobot_dataset import MultiLeRobotDataset
from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
from fastwam.utils import misc
from common import ROOT, BASE, JOINT, read, dump, sha

COHORT = read(ROOT/'COHORT.json')['episodes']
EPISODES = tuple(sorted(e['episode_index'] for e in COHORT if e['episode_rank']<2))


class SelectedMultiLeRobotDataset(MultiLeRobotDataset):
    def __init__(self, *args, episodes=None, **kw):
        assert episodes is not None and len(episodes)==1
        super().__init__(*args, episodes={n:list(EPISODES) for n in episodes}, **kw)


class SelectedBaseLerobotDataset(BaseLerobotDataset):
    multi_dataset_cls = SelectedMultiLeRobotDataset


class SelectedRobotVideoDataset(RobotVideoDataset):
    base_dataset_cls = SelectedBaseLerobotDataset


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    misc.register_work_dir(out)
    with initialize_config_dir(config_dir=str(BASE/'source/configs'), version_base='1.3'):
        cfg = compose(config_name='sim_robotwin', overrides=['task=robotwin_uncond_3cam_384_release_1e-4'])
    ds_cfg = OmegaConf.create(OmegaConf.to_container(cfg.data.train, resolve=True))
    ds_cfg._target_ = 'dataset.SelectedRobotVideoDataset'
    ds_cfg.dataset_dirs = ['/data/code/FastWAM/data/robotwin_h64_assets/extracted_dataset/robotwin2.0']
    ds_cfg.pretrained_norm_stats = read(BASE/'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']['stats']
    ds_cfg.val_set_proportion = 0.
    ds_cfg.is_training_set = False
    ds = instantiate(ds_cfg, use_text_embed_cache=False)
    records, checks = [], []
    test = {(s['episode_index'],s['frame_index']):s for s in read(JOINT/'INPUTS.json')}
    for ep in COHORT:
        episode = ep['episode_index']
        if ep['episode_rank'] < 2:
            start = int(ds.lerobot_dataset.episode_data_index['from'][EPISODES.index(episode)])
            sample = ds._get(start+ep['frame_index'])
            with np.load(ep['file']) as old:
                di = float(np.max(np.abs(sample['video'][:,0].numpy()-old['input_image'][0])))
                dp = float(np.max(np.abs(sample['proprio'][0].numpy()-old['proprio'][0])))
                assert di<=1e-6 and dp<=1e-6, (episode, di, dp)
                prompt = str(old['prompt'].item())
                assert sample['prompt']==prompt
            checks.append(dict(episode=episode, image_max_abs=di, proprio_max_abs=dp))
        for index, frame in enumerate(ep['frames']):
            sid = len(records)
            if ep['episode_rank']==2:
                row = dict(test[episode,frame])
                row['archived_id'] = row['id']
            else:
                sample = ds._get(start+frame)
                image = sample['video'][:,0].numpy().astype(np.float32)[None]
                proprio = sample['proprio'][0].numpy().astype(np.float32)[None]
                assert image.shape==(1,3,384,320) and proprio.shape==(1,14)
                assert np.isfinite(image).all() and np.isfinite(proprio).all()
                seed = 20261021+episode*1000+frame
                noise = torch.randn((1,32,14),generator=torch.Generator().manual_seed(seed)).numpy()
                path = out/f'state_{sid:04d}.npz'
                np.savez_compressed(path, input_image=image, proprio=proprio,
                    initial_noise=noise, prompt=np.asarray(prompt))
                row = dict(file=str(path), observation_sha256=sha(path), initial_noise_seed=seed)
            row.update(id=sid, episode_index=episode, task_index=ep['task_index'],
                frame_index=frame, sequence_index=index, split=ep['split'])
            records.append(row)
        print('DATA_EPISODE', ep['split'], episode, len(ep['frames']), flush=True)
    assert len(records)==read(ROOT/'COHORT.json')['states']
    dump(out/'INPUTS.json', records)
    dump(out/'CHECKS.json', checks)
    dump(out/'COMPLETE.json', dict(states=len(records), input_manifest_sha256=sha(out/'INPUTS.json'),
        checks_sha256=sha(out/'CHECKS.json')))
    return records
