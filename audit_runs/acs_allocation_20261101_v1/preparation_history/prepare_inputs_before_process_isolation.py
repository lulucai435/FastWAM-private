"""CPU-only input preparation: 24 predeclared new episodes plus two old gates.

No model is loaded. Selection uses task/episode IDs and fractional frame position,
not actions, model errors, or success. The root experiment owns final sealing.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
BASE = REPO / 'audit_runs/action_residual_acs_20261019_v1'
DATA = REPO / 'data/robotwin_h64_assets/extracted_dataset/robotwin2.0'
DEPS = REPO / 'data/robotwin_h64_assets'
SOURCE = BASE / 'source'
EPISODES = ()
OFFSETS = (37, 137)
PHASE_FRACTIONS = ((1, 3), (2, 3))
CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')

sys.path[:0] = [str(SOURCE/'src'), str(DEPS/'runtime_numpy126_v1'),
                str(DEPS/'runtime_extra_deps_v1'), str(DEPS/'runtime_deps_v1/rmbench_eval_deps')]
sys.modules.setdefault('prepare_inputs', sys.modules[__name__])
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('DIFFSYNTH_SKIP_DOWNLOAD', 'true')
os.environ.setdefault('HF_HOME', tempfile.mkdtemp(prefix='allocation-inputs-hf-', dir='/tmp'))
os.environ.setdefault('HF_DATASETS_CACHE', str(Path(os.environ['HF_HOME'])/'datasets'))

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from fastwam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
from fastwam.datasets.lerobot.lerobot.lerobot_dataset import MultiLeRobotDataset
from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
from fastwam.utils import misc


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(path)


def episode_ids(obj):
    if isinstance(obj, dict):
        if isinstance(obj.get('episode_index'), int):
            yield obj['episode_index']
        for value in obj.values():
            yield from episode_ids(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from episode_ids(value)


class SelectedMultiLeRobotDataset(MultiLeRobotDataset):
    def __init__(self, *args, episodes=None, **kwargs):
        assert episodes is not None and len(episodes) == 1
        super().__init__(*args, episodes={name: list(EPISODES) for name in episodes}, **kwargs)


class SelectedBaseLerobotDataset(BaseLerobotDataset):
    multi_dataset_cls = SelectedMultiLeRobotDataset


class SelectedRobotVideoDataset(RobotVideoDataset):
    base_dataset_cls = SelectedBaseLerobotDataset


def main():
    global EPISODES
    assert not (ROOT/'MANIFEST.json').exists(), 'Root experiment already sealed'
    assert not (ROOT/'INPUT_SOURCE_PINS.json').exists(), 'Inputs already prepared'
    torch.set_num_threads(4)
    out = ROOT/'inputs'
    out.mkdir(exist_ok=True)
    misc.register_work_dir(out)
    pins = {}
    print('INPUT_PREP_STAGE', 'history_and_source_hashes', flush=True)

    def pin(path, expected=None):
        path = Path(path).resolve()
        digest = sha(path)
        if expected is not None:
            assert digest == expected, f'Source hash mismatch: {path}'
        pins[str(path)] = digest

    history_paths = subprocess.check_output([
        'rg', '--files', str(REPO/'audit_runs'), '-g', 'INPUTS.json', '-g', 'COHORT.json',
        '-g', 'inputs.json', '-g', 'REUSED_INPUTS.json', '-g', '!**/source/**',
        '-g', '!**/.venv/**', '-g', '!**/node_modules/**', '-g', '!**/.git/**'], text=True).splitlines()
    history = []
    used = set()
    for name in sorted(history_paths):
        path = Path(name).resolve()
        if ROOT in path.parents:
            continue
        pin(path)
        ids = set(episode_ids(json.loads(path.read_text())))
        used.update(ids)
        history.append(dict(path=str(path), episode_indices=sorted(ids)))

    seed_inputs = BASE/'INPUTS.json'
    pin(seed_inputs)
    seed_rows = json.loads(seed_inputs.read_text())['states']
    blocks = sorted({(r['task_index'], r['task_block']) for r in seed_rows})
    assert len(blocks) == 12
    for path in sorted((DATA/'meta').glob('*.json*')):
        pin(path)
    metadata = {e['episode_index']: e for e in
                map(json.loads, (DATA/'meta/episodes.jsonl').read_text().splitlines())}
    episodes = []
    rows = []
    for task, block in blocks:
        for offset, (numerator, denominator) in zip(OFFSETS, PHASE_FRACTIONS):
            eid = block*500+offset
            assert eid not in used, f'Predeclared episode appears in historical inputs: {eid}'
            length = metadata[eid]['length']
            # Nearest stride-8 point to the fractional position; lower index on ties.
            frame = min(range(0, length, 8),
                        key=lambda f: (abs(denominator*f-numerator*(length-1)), f))
            parquet = DATA/f'data/chunk-{eid//1000:03d}/episode_{eid:06d}.parquet'
            videos = [DATA/f'videos/chunk-{eid//1000:03d}/observation.images.{camera}/episode_{eid:06d}.mp4'
                      for camera in CAMERAS]
            for path in [parquet, *videos]:
                pin(path)
            row = dict(id=len(rows), split='screen', evaluation_role='screen', task_index=task,
                       task_block=block, episode_index=eid, frame_index=frame, episode_length=length,
                       sequence_index=0, phase_fraction=[numerator, denominator],
                       observed_frame_fraction=frame/(length-1), initial_noise_seed=20261101+eid*1000+frame)
            rows.append(row)
            episodes.append(dict(task_index=task, task_block=block, episode_index=eid,
                                 episode_length=length, split='screen', frames=[frame],
                                 parquet_path=str(parquet), video_paths=list(map(str, videos))))

    cliff = REPO/'audit_runs/cache_cliff_20261029_v1/COHORT.json'
    pin(cliff)
    old_rows = json.loads(cliff.read_text())['rows']
    gates = []
    old_decoder_cohort = REPO/'audit_runs/dynamic_cache_budget_20261025_v1/COHORT.json'
    pin(old_decoder_cohort)
    pin(REPO/'audit_runs/dynamic_cache_budget_20261025_v1/dataset.py')
    old_decoder_episodes = json.loads(old_decoder_cohort.read_text())['episodes']
    for split in ('validation', 'test'):
        old = min((r for r in old_rows if r['split'] == split), key=lambda r: r['id'])
        row = dict(old, id=len(rows), archive_id=old['id'], evaluation_role='reproduction_gate',
                   arm_names=['full', 'global50', 'global60'])
        if split == 'validation':
            # The old development decoder froze the instruction at the episode's
            # early anchor, even for its frame-zero image/proprio observations.
            anchor = next(e for e in old_decoder_episodes if e['episode_index'] == row['episode_index'])
            row['prompt_source_frame_index'] = anchor['frame_index']
            row['prompt_source_file'] = anchor['file']
            pin(anchor['file'])
        else:
            row['prompt_source_frame_index'] = row['frame_index']
        eid = row['episode_index']
        pin(DATA/f'data/chunk-{eid//1000:03d}/episode_{eid:06d}.parquet')
        for camera in CAMERAS:
            pin(DATA/f'videos/chunk-{eid//1000:03d}/observation.images.{camera}/episode_{eid:06d}.mp4')
        pin(row['file'], row['observation_sha256'])
        archive = Path(row['archive_dir'])
        receipt_path = archive/'COMPLETE.json'
        pin(receipt_path)
        receipt = json.loads(receipt_path.read_text())
        for name, digest in receipt['files'].items():
            pin(archive/name, digest)
        rows.append(row)
        gates.append(row)

    policy = dict(task_blocks=[b for _, b in blocks], episode_offsets=list(OFFSETS),
                  selection='IDs only; offset37 at1/3 and offset137 at2/3; nearest stride8 frame, lower tie-break',
                  consulted_outcomes=False, screened_new_states=24, old_reproduction_gates=2,
                  new_prompt_policy='Use the actual selected-frame instruction; freeze it in the input npz.',
                  old_prompt_policy='Preserve archived npz exactly; validation uses historical episode-anchor instruction.',
                  scope='No episode reuse in checked historical input/cohort manifests. Seen tasks and recorded demonstrations; no claim of model-training novelty or unseen-task generalization.',
                  history_manifest_count=len(history), history_episode_count=len(used))
    cohort = dict(selection_policy=policy, episodes=episodes, rows=rows, historical_manifest_audit=history)
    write_json(ROOT/'COHORT.json', cohort)

    execution = BASE/'BASE_EXECUTION_MANIFEST.json'
    pin(execution)
    stats = json.loads(execution.read_text())['assets']['robotwin']['stats']
    pin(stats, json.loads(execution.read_text())['assets']['robotwin']['stats_sha'])
    source_manifest = BASE/'source_manifest.json'
    pin(source_manifest)
    for name, digest in json.loads(source_manifest.read_text())['files'].items():
        pin(BASE/name, digest)
    pin(REPO/'audit_runs/global_dynamic_cache_20261025_v1/decode_data.py')
    pin(__file__)

    EPISODES = tuple(sorted(r['episode_index'] for r in rows))
    assert len(EPISODES) == len(set(EPISODES)) == 26
    with initialize_config_dir(config_dir=str(SOURCE/'configs'), version_base='1.3'):
        cfg = compose(config_name='sim_robotwin', overrides=['task=robotwin_uncond_3cam_384_release_1e-4'])
    dc = OmegaConf.create(OmegaConf.to_container(cfg.data.train, resolve=True))
    dc._target_ = 'prepare_inputs.SelectedRobotVideoDataset'
    dc.dataset_dirs = [str(DATA)]
    dc.pretrained_norm_stats = stats
    dc.val_set_proportion = 0.
    dc.is_training_set = False
    (out/'DATA_CONFIG.yaml').write_text(OmegaConf.to_yaml(dc))
    print('INPUT_PREP_STAGE', 'instantiate_frozen_cpu_dataset', flush=True)
    dataset = instantiate(dc, use_text_embed_cache=False)
    starts = {eid: int(dataset.lerobot_dataset.episode_data_index['from'][i]) for i, eid in enumerate(EPISODES)}

    decode_gates = []
    for row in gates:
        sample = dataset._get(starts[row['episode_index']]+row['frame_index'])
        with np.load(row['file'], allow_pickle=False) as old:
            image_delta = float(np.max(np.abs(sample['video'][:, 0].numpy()-old['input_image'][0])))
            proprio_delta = float(np.max(np.abs(sample['proprio'][0].numpy()-old['proprio'][0])))
            prompt_equal = sample['prompt'] == str(old['prompt'].item())
            historical_prompt_sample = sample
            if row['prompt_source_frame_index'] != row['frame_index']:
                historical_prompt_sample = dataset._get(starts[row['episode_index']]+row['prompt_source_frame_index'])
            historical_prompt_equal = historical_prompt_sample['prompt'] == str(old['prompt'].item())
            noise = torch.randn((1, 32, 14), generator=torch.Generator().manual_seed(row['initial_noise_seed'])).numpy()
            noise_delta = float(np.max(np.abs(noise-old['initial_noise'])))
            gate = dict(id=row['id'], archive_id=row['archive_id'], split=row['split'],
                        image_max_abs=image_delta, proprio_max_abs=proprio_delta,
                        initial_noise_max_abs=noise_delta, current_frame_prompt_equal=prompt_equal,
                        historical_prompt_equal=historical_prompt_equal,
                        prompt_source_frame_index=row['prompt_source_frame_index'],
                        decoded_current_prompt=sample['prompt'], archived_prompt=str(old['prompt'].item()),
                        image_shape=list(old['input_image'].shape), proprio_shape=list(old['proprio'].shape),
                        initial_noise_shape=list(old['initial_noise'].shape))
            print('CPU_DECODE_GATE', gate, flush=True)
            if not (image_delta <= 1e-6 and proprio_delta <= 1e-6 and noise_delta == 0 and historical_prompt_equal):
                write_json(out/'DECODE_GATE_FAILURE.json', gate)
                raise AssertionError(gate)
        decode_gates.append(gate)

    for row in rows:
        if row['evaluation_role'] != 'screen':
            continue
        sample = dataset._get(starts[row['episode_index']]+row['frame_index'])
        image = sample['video'][:, 0].numpy().astype(np.float32)[None]
        proprio = sample['proprio'][0].numpy().astype(np.float32)[None]
        noise = torch.randn((1, 32, 14), generator=torch.Generator().manual_seed(row['initial_noise_seed'])).numpy()
        assert image.shape == (1, 3, 384, 320) and proprio.shape == (1, 14)
        assert np.isfinite(image).all() and np.isfinite(proprio).all() and np.isfinite(noise).all()
        path = out/f"state_{row['id']:05d}.npz"
        np.savez_compressed(path, input_image=image, proprio=proprio, initial_noise=noise,
                            prompt=np.asarray(sample['prompt']))
        row.update(file=str(path), observation_sha256=sha(path))
        pin(path)
        print('CPU_INPUT_PREPARED', row['id'], row['task_index'], row['episode_index'], row['frame_index'], flush=True)

    write_json(out/'INPUTS.json', rows)
    write_json(out/'DECODE_GATES.json', decode_gates)
    if (out/'DECODE_GATE_FAILURE.json').exists():
        initial = json.loads((out/'DECODE_GATE_FAILURE.json').read_text())
        initial['resolved_by'] = 'Verified historical decoder froze validation prompt at episode240/frame13; image/proprio/frame0 are exact. No archived input was changed.'
        write_json(out/'INITIAL_DECODE_GATE_DIAGNOSTIC.json', initial)
        (out/'DECODE_GATE_FAILURE.json').unlink()
    cohort['rows'] = rows
    write_json(ROOT/'COHORT.json', cohort)
    for path in [out/'INPUTS.json', out/'DECODE_GATES.json', out/'DATA_CONFIG.yaml', out/'dataset_stats.json', ROOT/'COHORT.json']:
        pin(path)
    write_json(ROOT/'INPUT_SOURCE_PINS.json', dict(source_pins=pins, selection_policy=policy,
               decoder_runtime=dict(python=sys.version, numpy=np.__version__, torch=torch.__version__,
                                    device='cpu', model_loaded=False), decode_gates=decode_gates))
    print('INPUTS_COMPLETE', dict(screen=24, reproduction_gate=2, source_pins=len(pins)), flush=True)


if __name__ == '__main__':
    main()
