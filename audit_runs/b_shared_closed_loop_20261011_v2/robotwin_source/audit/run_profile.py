"""Frozen RoboTwin H32 profile; no optimizer, environment, or weight mutation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('HF_HOME', f'/tmp/robotwin-head-hf-{os.getpid()}')

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from fastwam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
from fastwam.datasets.lerobot.lerobot.lerobot_dataset import MultiLeRobotDataset
from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
from fastwam.utils import misc

from attention_hooks import audit_attention, summarize_probabilities


ROOT = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get('FASTWAM_AUDIT_SOURCE', '/data/code/FastWAM'))
ASSETS = Path('/data/code/FastWAM/data/robotwin_h64_assets')
CKPT = ASSETS / 'release/robotwin_uncond_3cam_384.pt'
STATS = ASSETS / 'release/robotwin_uncond_3cam_384_dataset_stats.json'
DATA = ASSETS / 'extracted_dataset/robotwin2.0'
FROZEN_ROOT = Path('/data/code/FastWAM/audit_runs/head_aware_robotwin_20260929_v1/frozen_inputs_v1')
FIELDS = ('state_id', 'task_index', 'task_block', 'episode_index', 'rollout_phase',
          'frame_index', 'denoise_step', 'timestep', 'layer', 'head',
          'video_mass', 'action_mass', 'video_density', 'action_density',
          'specialization', 'entropy', 'video_entropy', 'action_entropy',
          'camera_0_mass', 'camera_1_mass', 'camera_2_mass',
          'camera_0_fraction', 'camera_1_fraction', 'camera_2_fraction')
SELECTED_EPISODES = tuple(sorted({int(s['episode_index']) for s in
    json.loads((ROOT / 'cohort_manifest.json').read_text())['states']}))


class SelectedMultiLeRobotDataset(MultiLeRobotDataset):
    def __init__(self, *args, episodes=None, **kwargs):
        assert episodes is not None and len(episodes) == 1
        episodes = {name: list(SELECTED_EPISODES) for name in episodes}
        super().__init__(*args, episodes=episodes, **kwargs)


class SelectedBaseLerobotDataset(BaseLerobotDataset):
    multi_dataset_cls = SelectedMultiLeRobotDataset


class SelectedRobotVideoDataset(RobotVideoDataset):
    base_dataset_cls = SelectedBaseLerobotDataset


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def make_model(output):
    misc.register_work_dir(output)
    with initialize_config_dir(config_dir=str(PROJECT / 'configs'), version_base=None):
        cfg = compose(config_name='sim_robotwin', overrides=[
            'task=robotwin_uncond_3cam_384_release_1e-4',
            f'ckpt={CKPT}', f'EVALUATION.dataset_stats_path={STATS}',
            f'EVALUATION.output_dir={output}', 'model.load_text_encoder=true',
        ])
    OmegaConf.save(cfg, output / 'resolved_config.yaml', resolve=True)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda')
    model.load_checkpoint(str(CKPT))
    model = model.to('cuda').eval()
    return model, cfg


def make_dataset(cfg):
    ds_cfg = OmegaConf.create(OmegaConf.to_container(cfg.data.train, resolve=True))
    ds_cfg._target_ = 'run_profile.SelectedRobotVideoDataset'
    ds_cfg.dataset_dirs = [str(DATA)]
    ds_cfg.pretrained_norm_stats = str(STATS)
    ds_cfg.val_set_proportion = 0.0
    ds_cfg.is_training_set = False
    dataset = instantiate(ds_cfg, use_text_embed_cache=False)
    return dataset


def make_model_and_dataset(output):
    model, cfg = make_model(output)
    return model, make_dataset(cfg)


def camera_ids(video_grid, video_tokens):
    # Concatenated image: high [256,320], then two wrists [128,160] each.
    # Use the model's observed post-patch grid; the released checkpoint has
    # 12x10=120 video tokens, but no count is assumed here.
    height, width = map(int, video_grid)
    assert height * width == video_tokens
    assert 384 % height == 0 and 320 % width == 0
    cell_h, cell_w = 384 // height, 320 // width
    assert 256 % cell_h == 0 and 128 % cell_h == 0 and 160 % cell_w == 0
    top_rows, half_cols = 256 // cell_h, 160 // cell_w
    assert top_rows + 128 // cell_h == height and 2 * half_cols == width
    result = np.zeros((height, width), dtype=np.int8)
    result[top_rows:, :half_cols] = 1
    result[top_rows:, half_cols:] = 2
    return result.ravel()


def input_for_state(model, state, frozen_manifest):
    state_id = int(state['state_id'])
    archive_path = FROZEN_ROOT / f'state_{state_id:03d}.npz'
    assert sha256(archive_path) == frozen_manifest['states'][str(state_id)]['sha256']
    with np.load(archive_path, allow_pickle=False) as archive:
        assert int(archive['state_id']) == state_id
        assert int(archive['episode_index']) == int(state['episode_index'])
        assert int(archive['frame_index']) == int(state['frame_index'])
        prompt = str(archive['prompt'].item())
        image = torch.from_numpy(archive['input_image'].copy()).to(device='cuda', dtype=model.torch_dtype)
        proprio = torch.from_numpy(archive['proprio'].copy()).to(device='cuda', dtype=model.torch_dtype)
        noise = torch.from_numpy(archive['initial_noise'].copy())
    assert image.shape == (1, 3, 384, 320) and proprio.shape == (1, 14)
    assert torch.isfinite(image).all() and torch.isfinite(proprio).all()
    assert noise.shape == (1, 32, 14) and noise.dtype == torch.float32
    kwargs = dict(prompt=prompt, input_image=image, action_horizon=32,
                  proprio=proprio, num_inference_steps=10, sigma_shift=5.0,
                  text_cfg_scale=1.0, negative_prompt='', rand_device='cpu',
                  initial_noise=noise, tiled=False, compile_action_infer=False,
                  return_sampling_metadata=True)
    return kwargs


def run_state(model, state, output, writer, frozen_manifest):
    state_id = int(state['state_id'])
    kwargs = input_for_state(model, state, frozen_manifest)
    torch.cuda.synchronize()
    start = time.monotonic()
    with torch.inference_mode():
        reference = model.infer_action(**kwargs)['action'].detach().cpu().float().numpy()
        with audit_attention(model, capture_probabilities=True) as trace:
            profiled = model.infer_action(**kwargs)['action'].detach().cpu().float().numpy()
    assert np.array_equal(reference, profiled), f'Profiling altered action at {state_id}'
    assert len(trace['p']) == 10 * model.mot.num_layers
    video_tokens = trace['video_tokens']
    action_tokens = trace['action_tokens']
    assert action_tokens == 32 and len(trace['masks']) == 1
    p = np.stack(trace['p']).reshape(10, model.mot.num_layers,
                                      model.mot.num_heads, action_tokens,
                                      video_tokens + action_tokens)
    mask = trace['masks'][0]
    assert trace['video_grid'] is not None
    cameras = camera_ids(trace['video_grid'], video_tokens)
    summary = summarize_probabilities(p, mask, video_tokens, cameras)
    raw_path = output / 'raw_attention' / f'state_{state_id:03d}.npz'
    np.savez_compressed(raw_path, p=p, mask=mask, camera_ids=cameras,
                        video_grid=np.asarray(trace['video_grid'], dtype=np.int16),
                        timesteps=np.asarray(trace['timesteps'], dtype=np.float32),
                        reference_action=reference, input_image=kwargs['input_image'].cpu().float().numpy(),
                        proprio=kwargs['proprio'].cpu().float().numpy(),
                        initial_noise=kwargs['initial_noise'].numpy(),
                        prompt=np.asarray(kwargs['prompt']))
    for step in range(10):
        for layer in range(model.mot.num_layers):
            for head in range(model.mot.num_heads):
                row = {field: state[field] for field in FIELDS[:6]}
                row.update(denoise_step=step, timestep=trace['timesteps'][step],
                           layer=layer, head=head)
                for field in FIELDS[10:]:
                    row[field] = float(summary[field][step, layer, head])
                writer.writerow(row)
    elapsed = time.monotonic() - start
    print(json.dumps(dict(state_id=state_id, seconds=round(elapsed, 2),
                          raw_bytes=raw_path.stat().st_size, video_tokens=video_tokens,
                          video_grid=trace['video_grid'],
                          action_tokens=action_tokens)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--state-ids', nargs='*', type=int)
    args = parser.parse_args()
    assert torch.cuda.is_available(), 'A CUDA worker is required'
    torch.set_num_threads(8)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'raw_attention').mkdir()
    manifest_path = ROOT / 'cohort_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    frozen_path = FROZEN_ROOT / 'FROZEN_INPUTS_COMPLETE.json'
    frozen_manifest = json.loads(frozen_path.read_text())
    assert frozen_manifest['cohort_sha256'] == sha256(manifest_path)
    assert len(frozen_manifest['states']) == 108
    selected = set(range(len(manifest['states']))) if args.state_ids is None else set(args.state_ids)
    assert selected and selected <= set(range(108))
    (output / 'run_metadata.json').write_text(json.dumps({
        'checkpoint': str(CKPT), 'checkpoint_sha256': sha256(CKPT),
        'stats': str(STATS), 'stats_sha256': sha256(STATS),
        'source_manifest_sha256': sha256(PROJECT / 'SOURCE_MANIFEST.json')
            if (PROJECT / 'SOURCE_MANIFEST.json').is_file() else None,
        'cohort_sha256': sha256(manifest_path), 'selected_states': sorted(selected),
        'frozen_inputs_manifest_sha256': sha256(frozen_path),
        'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
        'numpy': np.__version__, 'mode': 'frozen_eager_no_training',
    }, indent=2) + '\n')
    model, _cfg = make_model(output)
    with (output / 'head_profile_per_state.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for state in manifest['states']:
            if state['state_id'] in selected:
                run_state(model, state, output, writer, frozen_manifest)
                f.flush()
    (output / 'PROFILE_COMPLETE.json').write_text(json.dumps({
        'state_ids': sorted(selected), 'raw_archives': len(selected),
        'expected_rows': len(selected) * 10 * model.mot.num_layers * model.mot.num_heads,
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
