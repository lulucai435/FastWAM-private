"""Freeze new episode-level splits before measuring any cached model output."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT.parent
DATA = AUDIT.parent / 'data/robotwin_h64_assets/extracted_dataset/robotwin2.0'
CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
EXTRA = {'move_playingcard_away': 16, 'press_stapler': 41, 'stamp_seal': 53, 'turn_switch': 54}
SEED = 20261125


def read(path):
    return json.loads(path.read_text())


def main():
    out = ROOT / 'COHORT.json'
    assert not out.exists(), 'The task data split is frozen'
    task_map = {row['official_task_name']: row['dataset_task_block']
                for row in read(AUDIT/'corrected_budget_sr_20261109_v1/TASKS.json')}
    task_map.update(EXTRA)
    assert len(task_map) == 16 and len(set(task_map.values())) == 16
    excluded = set()
    for name in ('global_dynamic_cache_20261025_v1', 'full_trajectory_similarity_20261121_v1',
                 'corrected_budget_frontier_20261108_v1'):
        cohort = read(AUDIT/name/'COHORT.json')
        for key in ('episodes', 'states'):
            rows = cohort.get(key, [])
            if isinstance(rows, list):
                excluded.update(row['episode_index'] for row in rows if 'episode_index' in row)
    excluded.update(block*500+20 for block in EXTRA.values())
    candidates = defaultdict(list)
    meta = DATA/'meta/episodes.jsonl'
    with meta.open() as stream:
        for line in stream:
            row = json.loads(line)
            index = row['episode_index']
            if index not in excluded and row['length'] >= 74:
                candidates[index//500].append(row)
    rng = random.Random(SEED)
    episodes = []
    for task, block in task_map.items():
        # The mapping is by RoboTwin task semantics; inspect separate demo prompts.
        selected = rng.sample(candidates[block], 14)
        for j, row in enumerate(selected):
            ep, length = row['episode_index'], row['length']
            chunk = f'chunk-{ep//1000:03d}'
            parquet = DATA/'data'/chunk/f'episode_{ep:06d}.parquet'
            paths = [DATA/'videos'/chunk/f'observation.images.{cam}'/f'episode_{ep:06d}.mp4' for cam in CAMERAS]
            assert all(p.is_file() and p.stat().st_size > 0 for p in [parquet,*paths])
            legal = range(0,length-8,8)
            frames = [min(legal,key=lambda x: (abs(x-percent*(length-1)),x)) for percent in (.10,.50,.85)]
            assert len(set(frames)) == 3
            episodes.append(dict(task=task, episode_index=ep, split='calibration' if j<8 else 'validation',
                length=length, frames=frames, representative_prompt=row['tasks'][0],
                parquet_path=str(parquet), video_paths=list(map(str,paths))))
    counts = Counter(x['split'] for x in episodes)
    assert counts == {'calibration':128,'validation':96}
    out.write_text(json.dumps(dict(seed=SEED, dataset=str(DATA), task_map=task_map, episodes=episodes,
        excluded_episodes=sorted(excluded), metadata_sha256=hashlib.sha256(meta.read_bytes()).hexdigest()),
        ensure_ascii=False,indent=2)+'\n')
    print('FROZEN',len(task_map),'tasks',dict(counts),'states',sum(len(e['frames']) for e in episodes))


if __name__ == '__main__':
    main()
