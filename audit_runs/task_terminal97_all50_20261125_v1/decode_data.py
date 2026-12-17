"""Decode frozen episode/frame pairs on CPU and publish complete per-task manifests."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from fastwam.datasets.lerobot import base_lerobot_dataset
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from fastwam.utils import misc

from prepare_data import ROOT, LEGACY, read, write_atomic

sys.path.insert(0, str(LEGACY))
import decode_inputs as legacy
from decode_inputs import SelectedRobotVideoDataset

BASE = legacy.BASE


def load_dataset(cohort, records, out):
    legacy.EPISODES = tuple(sorted(r['episode_index'] for r in records))
    # A failed read must stop at the offending frame instead of substituting a random frame.
    base_lerobot_dataset.MAX_GETITEM_ATTEMPT = 1
    misc.register_work_dir(out)
    with initialize_config_dir(config_dir=str(BASE/'source/configs'), version_base='1.3'):
        cfg = compose(config_name='sim_robotwin', overrides=['task=robotwin_uncond_3cam_384_release_1e-4'])
    dc = OmegaConf.create(OmegaConf.to_container(cfg.data.train, resolve=True))
    dc._target_ = '__main__.SelectedRobotVideoDataset'
    dc.dataset_dirs = [cohort['dataset']]
    dc.pretrained_norm_stats = read(BASE/'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']['stats']
    dc.val_set_proportion = 0.
    dc.is_training_set = False
    dataset = instantiate(dc, use_text_embed_cache=False)
    assert not dataset.skip_padding_as_possible
    source = dataset.lerobot_dataset.multi_dataset._datasets[0]
    source.video_backend = 'pyav'
    starts = dict(zip(legacy.EPISODES, map(int,dataset.lerobot_dataset.episode_data_index['from'])))
    return dataset, source, starts


def decode_observation(dataset, source, start, row, frame, out, noise):
    ep = row['episode_index']
    source_row = source.hf_dataset[start+frame]
    assert source_row['episode_index'].item() == ep and source_row['frame_index'].item() == frame
    expected = DEFAULT_PROMPT.format(task=source.meta.tasks[source_row['task_index'].item()])
    path = out / f'ep{ep:06d}_f{frame:04d}.npz'
    if not path.exists():
        sample = dataset._get(start+frame)
        assert sample['prompt'] == expected, (ep,frame)
        image = sample['video'][:,0].numpy().astype(np.float32)[None]
        proprio = sample['proprio'][0].numpy().astype(np.float32)[None]
        assert image.shape == (1,3,384,320) and proprio.shape == (1,14)
        assert np.isfinite(image).all() and np.isfinite(proprio).all()
        tmp = path.with_suffix('.tmp')
        with tmp.open('wb') as stream:
            np.savez_compressed(stream,input_image=image,proprio=proprio,initial_noise=noise,prompt=np.asarray(expected))
        tmp.replace(path)
    else:
        with np.load(path, allow_pickle=False) as obs:
            assert str(obs['prompt']) == expected and obs['input_image'].shape == (1,3,384,320)
            assert obs['proprio'].shape == (1,14) and np.array_equal(obs['initial_noise'],noise)
    return dict(task=row['task'],episode_index=ep,frame_index=frame,split=row['split'],file=str(path),
                observation_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=('calibration','validation'))
    parser.add_argument('--legacy-tasks-only', action='store_true', help='Prioritize corrected observations for historical 16 tasks')
    args = parser.parse_args()
    split = args.split
    cohort = read(ROOT/'COHORT.json')
    out = ROOT/'inputs'/split
    reused = read(out/'REUSED.json')
    available = {(r['episode_index'], r['frame_index']):r for r in reused}
    old_tasks = read(LEGACY/'COHORT.json')['task_map']
    tasks = list(dict.fromkeys([*old_tasks, *([] if args.legacy_tasks_only else cohort['tasks'])]))
    states = defaultdict(list)
    for row in cohort['episodes']:
        if row['split'] == split and row['task'] in tasks:
            states[row['task']].append(row)
    pending = [r for task in tasks if not (out/task/'INPUTS.json').exists() for r in states[task]
               if any((r['episode_index'],f) not in available for f in r['frames'])]
    if pending:
        dataset,source,starts = load_dataset(cohort,pending,out)
        noise = torch.randn((1,32,14),generator=torch.Generator().manual_seed(42)).numpy()
    for task in tasks:
        manifest = out/task/'INPUTS.json'
        if manifest.exists():
            continue
        result = []
        for row in states[task]:
            for frame in row['frames']:
                key = (row['episode_index'],frame)
                obs = available.get(key)
                if obs is None:
                    obs = decode_observation(dataset,source,starts[key[0]],row,frame,out,noise)
                result.append(obs)
        assert len(result) == 3*(8 if split=='calibration' else 6)
        write_atomic(manifest,result)
        print('PUBLISHED',split,task,len(result),flush=True)
    if set(tasks) == set(cohort['tasks']):
        all_rows = [r for task in cohort['tasks'] for r in read(out/task/'INPUTS.json')]
        assert len({(r['episode_index'],r['frame_index']) for r in all_rows}) == len(all_rows) == 50*3*(8 if split=='calibration' else 6)
        write_atomic(out/'INPUTS.json',all_rows)
    print('DONE',split,len(tasks),'native tasks',flush=True)


if __name__ == '__main__':
    main()
