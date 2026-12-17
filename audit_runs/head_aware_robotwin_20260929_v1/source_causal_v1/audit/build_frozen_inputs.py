"""Decode and pin every RoboTwin planning input once on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from fastwam.utils import misc
from run_profile import DATA, PROJECT, ROOT, SELECTED_EPISODES, STATS


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'frozen_inputs_v1')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.resume)
    misc.register_work_dir(output)
    with initialize_config_dir(config_dir=str(PROJECT / 'configs'), version_base=None):
        cfg = compose(config_name='sim_robotwin', overrides=[
            'task=robotwin_uncond_3cam_384_release_1e-4'])
    ds_cfg = OmegaConf.create(OmegaConf.to_container(cfg.data.train, resolve=True))
    ds_cfg._target_ = 'run_profile.SelectedRobotVideoDataset'
    ds_cfg.dataset_dirs = [str(DATA)]
    ds_cfg.pretrained_norm_stats = str(STATS)
    ds_cfg.val_set_proportion = 0.0
    ds_cfg.is_training_set = False
    dataset = instantiate(ds_cfg, use_text_embed_cache=False)
    cohort_path = ROOT / 'cohort_manifest.json'
    cohort = json.loads(cohort_path.read_text())
    archive_meta = {}
    for state in cohort['states']:
        episode = int(state['episode_index'])
        archive = output / f"state_{state['state_id']:03d}.npz"
        seed = int(state['initial_noise_seed'])
        if archive.is_file():
            assert args.resume
            with np.load(archive, allow_pickle=False) as frozen:
                assert int(frozen['state_id']) == state['state_id']
                assert int(frozen['episode_index']) == episode
                assert int(frozen['frame_index']) == state['frame_index']
                assert frozen['input_image'].shape == (1, 3, 384, 320)
                assert frozen['proprio'].shape == (1, 14)
                assert frozen['initial_noise'].shape == (1, 32, 14)
            archive_meta[str(state['state_id'])] = {
                'sha256': sha256(archive), 'bytes': archive.stat().st_size,
                'episode_index': episode, 'frame_index': state['frame_index'],
                'seed': seed,
            }
            print(json.dumps({'state_id': state['state_id'], 'reused': True}), flush=True)
            continue
        index = int(dataset.lerobot_dataset.episode_data_index['from'][
            SELECTED_EPISODES.index(episode)]) + int(state['frame_index'])
        sample = dataset._get(index)
        image = sample['video'][:, 0].contiguous().numpy().astype(np.float32)
        proprio = sample['proprio'][0].contiguous().numpy().astype(np.float32)
        assert image.shape == (3, 384, 320) and proprio.shape == (14,)
        assert np.isfinite(image).all() and np.isfinite(proprio).all()
        generator = torch.Generator(device='cpu').manual_seed(seed)
        noise = torch.randn((1, 32, 14), generator=generator,
                            dtype=torch.float32).numpy()
        np.savez_compressed(archive, input_image=image[None], proprio=proprio[None],
                            initial_noise=noise, prompt=np.asarray(sample['prompt']),
                            state_id=np.asarray(state['state_id']),
                            episode_index=np.asarray(episode), frame_index=np.asarray(state['frame_index']))
        archive_meta[str(state['state_id'])] = {
            'sha256': sha256(archive), 'bytes': archive.stat().st_size,
            'episode_index': episode, 'frame_index': state['frame_index'],
            'seed': seed,
        }
        print(json.dumps({'state_id': state['state_id'],
                          'bytes': archive.stat().st_size}), flush=True)
    assert len(archive_meta) == 108
    (output / 'FROZEN_INPUTS_COMPLETE.json').write_text(json.dumps({
        'cohort_sha256': sha256(cohort_path),
        'dataset_metadata_sha256': cohort['metadata_sha256'],
        'stats_sha256': sha256(STATS),
        'states': archive_meta,
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
