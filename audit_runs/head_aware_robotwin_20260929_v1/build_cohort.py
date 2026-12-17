"""Pin a deterministic, task-diverse frozen-state cohort from RoboTwin 2.0."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = Path('/data/code/FastWAM/data/robotwin_h64_assets/extracted_dataset/robotwin2.0')
# Each consecutive 500-episode block is a distinct RoboTwin task family.
# The chosen blocks span simple, bimanual, ordered, articulated, and long tasks.
TASK_BLOCKS = (0, 2, 3, 5, 9, 11, 18, 19, 22, 27, 42, 49)
EPISODE_OFFSETS = (20, 240, 460)
PHASES = ('early', 'middle', 'late')
FRACTIONS = (0.10, 0.50, 0.85)
SEED_BASE = 20260929


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    metadata = DATA / 'meta/episodes.jsonl'
    selected = {block * 500 + offset for block in TASK_BLOCKS for offset in EPISODE_OFFSETS}
    episodes = {}
    with metadata.open() as f:
        for line in f:
            entry = json.loads(line)
            episode = entry['episode_index']
            if episode in selected:
                episodes[episode] = entry
    assert set(episodes) == selected
    rows = []
    for task_index, block in enumerate(TASK_BLOCKS):
        for episode_offset in EPISODE_OFFSETS:
            episode = block * 500 + episode_offset
            meta = episodes[episode]
            length = int(meta['length'])
            assert length >= 65
            parquet = DATA / f'data/chunk-{episode // 1000:03d}/episode_{episode:06d}.parquet'
            videos = {
                camera: str(DATA / f'videos/chunk-{episode // 1000:03d}/observation.images.{camera}/episode_{episode:06d}.mp4')
                for camera in ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
            }
            assert parquet.is_file() and all(Path(path).is_file() for path in videos.values())
            for phase, fraction in zip(PHASES, FRACTIONS):
                frame = round((length - 1) * fraction)
                rows.append({
                    'state_id': len(rows), 'task_block': block, 'task_index': task_index,
                    'episode_index': episode, 'episode_length': length,
                    'rollout_phase': phase, 'frame_index': frame,
                    'frame_fraction': frame / (length - 1),
                    'instruction': meta['tasks'][0],
                    'parquet_path': str(parquet), 'video_paths': videos,
                    'initial_noise_seed': SEED_BASE + len(rows),
                })
    assert len(rows) == 108
    output = {
        'protocol': 'RoboTwin frozen H32 Action-DiT head-functionality audit',
        'dataset_root': str(DATA), 'metadata_sha256': sha256(metadata),
        'selection': {'task_blocks': TASK_BLOCKS, 'episodes_per_task': 3,
                      'states_per_episode': 3, 'episode_offsets': EPISODE_OFFSETS,
                      'phase_fractions': FRACTIONS},
        'states': rows,
    }
    target = ROOT / 'cohort_manifest.json'
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print(f'{target}: {len(rows)} states, {len(TASK_BLOCKS)} tasks, 36 episodes')


if __name__ == '__main__':
    main()
