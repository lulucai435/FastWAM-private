"""Freeze an outcome-blind RoboTwin cohort with an audited task-to-block mapping."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import random
import re

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT.parent
LEGACY = AUDIT / 'task_terminal97_compare_v1'
DATA = AUDIT.parent / 'data/robotwin_h64_assets/extracted_dataset/robotwin2.0'
TEMPLATES = AUDIT / 'next_wam_20261022_v1/fastwam_source/third_party/RoboTwin/description/task_instruction'
SEED = 20261125
CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')


def read(path):
    return json.loads(path.read_text())


def write_atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, ensure_ascii=False) + '\n'
    if path.exists():
        if path.read_text() != data:
            raise ValueError(f'{path} disagrees with the frozen manifest')
        return
    temp = path.with_suffix('.tmp')
    temp.write_text(data)
    temp.replace(path)


def normalize(text):
    return ' '.join(text.lower().strip().rstrip('.!?').split())


def matcher(task):
    doc = read(TEMPLATES / f'{task}.json')
    patterns = []
    for template in doc['seen'] + doc['unseen']:
        parts = re.split(r'(\{[^{}]+\})', normalize(template))
        patterns.append(''.join('.+?' if part.startswith('{') else re.escape(part) for part in parts))
    return re.compile('(?:' + '|'.join(patterns) + ')')


def task_map(native, checks):
    # Evaluate independently of native list order and compare the winner with every alternative.
    matchers = {task: matcher(task) for task in native}
    mapping = defaultdict(list)
    evidence = []
    for block, episodes in sorted(checks.items()):
        counts = Counter()
        per_episode = []
        for row in episodes:
            prompts = [normalize(p) for p in row['tasks'][:6]]
            votes = {task: sum(pattern.fullmatch(p) is not None for p in prompts)
                     for task, pattern in matchers.items()}
            counts.update(votes)
            per_episode.append((row['episode_index'], votes))
        (task, top), (runner, second) = counts.most_common(2)
        print('BLOCK', block, task, top, 'runner', runner, second, flush=True)
        if top < .25 * len(episodes) * 6 or top <= 2 * second:
            raise ValueError(f'Ambiguous dataset block {block}: {counts.most_common(3)}')
        exceptions = []
        for row, (_, votes) in zip(episodes, per_episode):
            if votes[task] > max(v for t, v in votes.items() if t != task):
                continue
            prompts = [normalize(p) for p in row['tasks']]
            all_votes = Counter({name: sum(pattern.fullmatch(p) is not None for p in prompts)
                                 for name, pattern in matchers.items()})
            if all_votes[task] <= max(v for t, v in all_votes.items() if t != task):
                raise ValueError(f"Conflicting episode {row['episode_index']}: {all_votes.most_common(4)}")
            exceptions.append(dict(episode_index=row['episode_index'], prompts_checked=len(prompts), top=all_votes[task]))
        mapping[task].append(block)
        evidence.append(dict(block=block, native_task=task, checked_episodes=[r['episode_index'] for r in episodes],
                             prompts_checked=len(episodes)*6, matches=top, runner_up=runner, runner_up_matches=second,
                             resolved_by_all_prompts=exceptions, example=episodes[0]['tasks'][0]))
    if set(mapping) != set(native) or len(checks) != 50:
        raise ValueError('Unexpected native coverage or dataset layout')
    return dict(mapping), evidence


def verify_population(metadata, native):
    """Check the claimed task's first six instructions for every dataset episode."""
    patterns = {task: matcher(task) for task in native}
    counts = defaultdict(Counter)
    with metadata.open() as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            assert row['episode_index'] == i
            task = native[i//550]
            prompts = [normalize(p) for p in row['tasks'][:6]]
            hits = sum(patterns[task].fullmatch(p) is not None for p in prompts)
            counts[task]['episodes'] += 1
            counts[task]['checked'] += len(prompts)
            counts[task]['matches'] += hits
            if hits < max(1, len(prompts)//2):
                raise ValueError(f"Population audit disagreement at episode {i}, native task {task}")
    assert len(counts) == 50 and all(x['episodes'] == 550 for x in counts.values())
    write_atomic(ROOT/'POPULATION_AUDIT.json',{'episodes':sum(c['episodes'] for c in counts.values()),
        'prompts_checked':sum(c['checked'] for c in counts.values()),'matches':sum(c['matches'] for c in counts.values()),
        'per_task':dict(counts)})


def episode_record(task, row, split):
    ep, length = row['episode_index'], row['length']
    chunk = f'chunk-{ep // 1000:03d}'
    parquet = DATA / 'data' / chunk / f'episode_{ep:06d}.parquet'
    videos = [DATA / 'videos' / chunk / f'observation.images.{cam}' / f'episode_{ep:06d}.mp4' for cam in CAMERAS]
    if any(not p.is_file() or p.stat().st_size == 0 for p in [parquet, *videos]):
        raise FileNotFoundError(f'Missing data for {ep}')
    legal = range(0, length-8, 8)
    frames = [min(legal, key=lambda x: (abs(x-p*(length-1)), x)) for p in (.10, .50, .85)]
    assert len(set(frames)) == 3
    return dict(task=task, episode_index=ep, split=split, length=length, frames=frames,
                representative_prompt=row['representative_prompt'], parquet_path=str(parquet), video_paths=list(map(str, videos)))


def main():
    native = read(AUDIT / 'cross_task_dynamic_sr_20261125_v1/PROTOCOL.json')['tasks']
    assert len(native) == len(set(native)) == 50
    old = read(LEGACY / 'COHORT.json')
    metadata = DATA / 'meta/episodes.jsonl'
    assert hashlib.sha256(metadata.read_bytes()).hexdigest() == old['metadata_sha256']
    candidates = defaultdict(list)
    checks = defaultdict(list)
    excluded = set(old['excluded_episodes'])
    with metadata.open() as stream:
        for line in stream:
            row = json.loads(line)
            ep = row['episode_index']
            block, offset = divmod(ep, 550)
            if offset % 25 == 0 or offset == 549:
                checks[block].append(row)
            if ep not in excluded and row['length'] >= 74:
                short = dict(episode_index=ep, length=row['length'], representative_prompt=row['tasks'][0])
                candidates[block].append(short)
    verify_population(metadata, native)
    mapping, evidence = task_map(native, checks)
    assert all(mapping[t] == [i] for i,t in enumerate(native))
    write_atomic(ROOT / 'TASK_BLOCKS.json', {'source':str(metadata), 'native_templates':str(TEMPLATES),
        'episodes_per_block':550, 'method':'23 episodes including both boundaries per 550-episode block, first 6 prompts of each, full-string native template matching against all 50 tasks; ambiguous episodes compared on every prompt',
        'native_to_blocks':mapping, 'blocks':evidence})
    old_audit = []
    records = []
    for row in old['episodes']:
        ep = row['episode_index']
        actual = native[ep//550]
        keep = row['task'] == actual
        old_audit.append(dict(episode_index=ep, old_label=row['task'], native_task=actual, split=row['split'], reused=keep))
        if keep:
            records.append(row)
    write_atomic(ROOT/'LEGACY_EPISODE_AUDIT.json',old_audit)
    unavailable = set(excluded) | {r['episode_index'] for r in old['episodes']}
    for i,task in enumerate(native):
        rng = random.Random(f'{SEED}/{task}')
        pool = [row for row in candidates[i] if row['episode_index'] not in unavailable]
        rng.shuffle(pool)
        for split, count in (('calibration',8),('validation',6)):
            missing = count - sum(row['task'] == task and row['split'] == split for row in records)
            for _ in range(missing):
                records.append(episode_record(task, pool.pop(), split))
    assert len({row['episode_index'] for row in records}) == len(records) == 700
    counts = Counter((r['task'],r['split']) for r in records)
    assert all(counts[task,'calibration'] == 8 and counts[task,'validation'] == 6 for task in native)
    selected = {r['episode_index']:r for r in records}
    selected_prompts = {}
    with metadata.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['episode_index'] in selected:
                selected_prompts[row['episode_index']] = row['tasks']
    # Check every frozen episode against competing task names using its own instructions.
    matchers = {task: matcher(task) for task in native}
    for ep, row in selected.items():
        p = [normalize(t) for t in selected_prompts[ep]]
        votes = Counter({t:sum(m.fullmatch(x) is not None for x in p[:6]) for t,m in matchers.items()})
        task = row['task']
        if votes[task] <= max(v for t,v in votes.items() if t!=task):
            votes = Counter({t:sum(m.fullmatch(x) is not None for x in p) for t,m in matchers.items()})
        if votes[task] <= max(v for t,v in votes.items() if t!=task):
            raise ValueError(f'Unverified native task for episode {ep}: {votes.most_common(3)}')
    write_atomic(ROOT/'COHORT.json',dict(seed=SEED,dataset=str(DATA),tasks=native,native_to_blocks=mapping,
        episodes_per_block=550, policy='Keep legacy samples only when their own task label is verified. Exclude all other legacy episodes and prior named holdouts from the replacement pool. Fill 8 calibration and 6 disjoint validation episodes per task deterministically with no outcome labels; each episode has 3 prespecified stride-8 observations.',
        reused_cohort=str(LEGACY/'COHORT.json'),metadata_sha256=old['metadata_sha256'],excluded_episodes=sorted(excluded),episodes=records))
    # Ensure legacy NPZ files refer to the precise episode/frame, even if the old loader had a retry.
    expected_taskids = {}
    for r in old_audit:
        if r['reused']:
            ep = r['episode_index']
            row = selected[ep]
            table = pq.read_table(row['parquet_path'],columns=['episode_index','frame_index','task_index'])
            for frame in row['frames']:
                assert table['episode_index'][frame].as_py() == ep and table['frame_index'][frame].as_py() == frame
                expected_taskids[ep,frame] = table['task_index'][frame].as_py()
    ids = set(expected_taskids.values())
    task_text = {}
    with (DATA/'meta/tasks.jsonl').open() as stream:
        for line in stream:
            r = json.loads(line)
            if r['task_index'] in ids:
                task_text[r['task_index']] = r['task']
    for split in ('calibration','validation'):
        old_inputs = read(LEGACY/'inputs'/split/'INPUTS.json')
        valid = [r for r in old_inputs if (r['episode_index'],r['frame_index']) in expected_taskids]
        for r in valid:
            path = Path(r['file'])
            assert hashlib.sha256(path.read_bytes()).hexdigest() == r['observation_sha256']
            with np.load(path, allow_pickle=False) as obs:
                ep, frame = r['episode_index'], r['frame_index']
                expected = task_text[expected_taskids[ep,frame]]
                assert str(obs['prompt']) == "A video recorded from a robot's point of view executing the following instruction: " + expected, (ep,frame)
        write_atomic(ROOT/'inputs'/split/'REUSED.json',valid)
        for task in native:
            part = [r for r in valid if r['task']==task]
            if len(part) == 3*(8 if split=='calibration' else 6):
                write_atomic(ROOT/'inputs'/split/task/'INPUTS.json',part)
    print('Frozen 50 tasks, 550 episodes/task; old invalid:',Counter(r['split'] for r in old_audit if not r['reused']), flush=True)


if __name__ == '__main__':
    main()
