"""Independently verify the frozen CPU observation manifests and write a receipt."""
import argparse
from collections import defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from prepare_data import LEGACY, ROOT, read, write_atomic

PREFIX = "A video recorded from a robot's point of view executing the following instruction: "


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=('calibration', 'validation'))
    parser.add_argument('--legacy-tasks-only', action='store_true')
    args = parser.parse_args()
    cohort = read(ROOT/'COHORT.json')
    tasks = list(read(LEGACY/'COHORT.json')['task_map']) if args.legacy_tasks_only else cohort['tasks']
    base = ROOT/'inputs'/args.split
    episodes = [r for r in cohort['episodes'] if r['split']==args.split and r['task'] in tasks]
    expected = defaultdict(dict)
    validation_eps = {r['episode_index'] for r in cohort['episodes'] if r['split']=='validation'}
    calibration_eps = {r['episode_index'] for r in cohort['episodes'] if r['split']=='calibration'}
    assert not validation_eps & calibration_eps
    for row in episodes:
        ep = row['episode_index']
        assert cohort['tasks'][ep//cohort['episodes_per_block']] == row['task']
        table = pq.read_table(row['parquet_path'], columns=['episode_index', 'frame_index', 'task_index'])
        for frame in row['frames']:
            assert table['episode_index'][frame].as_py() == ep and table['frame_index'][frame].as_py() == frame
            expected[row['task']][ep,frame] = table['task_index'][frame].as_py()
    required = {i for ids in expected.values() for i in ids.values()}
    task_text = {}
    with (Path(cohort['dataset'])/'meta/tasks.jsonl').open() as stream:
        for line in stream:
            r = json.loads(line)
            if r['task_index'] in required:
                task_text[r['task_index']] = r['task']
    assert set(task_text)==required
    noise = None
    aggregate = []
    for task in tasks:
        rows = read(base/task/'INPUTS.json')
        assert len(rows)==len(expected[task])==3*(8 if args.split=='calibration' else 6)
        assert {(r['episode_index'],r['frame_index']) for r in rows} == set(expected[task])
        for r in rows:
            assert r['task']==task and r['split']==args.split
            data = Path(r['file']).read_bytes()
            assert hashlib.sha256(data).hexdigest() == r['observation_sha256']
            prompt = PREFIX + task_text[expected[task][r['episode_index'],r['frame_index']]]
            with np.load(BytesIO(data),allow_pickle=False) as obs:
                assert obs['prompt'].item()==prompt
                for name, shape in [('input_image',(1,3,384,320)),('proprio',(1,14)),('initial_noise',(1,32,14))]:
                    value = obs[name]
                    assert value.shape==shape and value.dtype==np.float32 and np.isfinite(value).all()
                if noise is None:
                    noise = obs['initial_noise']
                assert np.array_equal(obs['initial_noise'],noise)
        aggregate.extend(rows)
    assert len({r['file'] for r in aggregate})==len(aggregate)
    if not args.legacy_tasks_only:
        saved = read(base/'INPUTS.json')
        assert saved==aggregate
    suffix = '_old16' if args.legacy_tasks_only else ''
    path = base/f'VERIFIED{suffix}.json'
    write_atomic(path,dict(split=args.split,tasks=len(tasks),episodes=len(episodes),observations=len(aggregate),
        cohort_sha256=hashlib.sha256((ROOT/'COHORT.json').read_bytes()).hexdigest(),
        inputs_sha256=hashlib.sha256(json.dumps(aggregate,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        checks=['frozen task keys and disjoint episodes', 'exact episode/frame task_index and saved prompt', 'observation file SHA256',
                'image, proprio and noise shapes, float32 dtypes and finite values', 'identical seed-42 noise at all observations']))
    print(path, len(aggregate),'verified observations',flush=True)


if __name__ == '__main__':
    main()
