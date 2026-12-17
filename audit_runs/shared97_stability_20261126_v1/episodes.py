"""Resample the original calibration scale: 12 tasks, one episode each, three states."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
CAL = ROOT.parent / 'task_terminal97_all50_20261125_v1'
sys.path.insert(0, str(ROOT.parent / 'acs_allocation_20261101_v1'))
from schedule_solver import mask_score, solve_schedule


def main():
    bank = json.loads((CAL/'SCHEDULES.json').read_text())
    official = np.asarray(bank['shared50']['mask'], dtype=bool)
    design = json.loads((CAL/'COHORT.json').read_text())
    tasks = sorted(bank['by_task'])
    dataset = {t: {} for t in tasks}
    for ep in design['episodes']:
        if ep['split'] != 'calibration':
            continue
        task, i = ep['task'], ep['episode_index']
        cosines = []
        for frame in ep['frames']:
            path = CAL/'calibration/states'/task/f'ep{i:06d}_f{frame:04d}.npz'
            record = json.loads(path.with_suffix('.json').read_text())
            assert hashlib.sha256(path.read_bytes()).hexdigest() == record['output_sha256']
            with np.load(path, allow_pickle=False) as z:
                cosines.append(z['cosine'].astype(np.float64))
        assert len(cosines) == 3
        dataset[task][i] = np.mean(cosines, axis=0)
    for task, values in dataset.items():
        assert len(values) == 8
        np.testing.assert_allclose(np.mean(list(values.values()), axis=0),
                                   np.load(CAL/'calibration/tables'/f'{task}.npy'), atol=1e-12, rtol=0)
    rng_seed = 20261126
    rng = np.random.default_rng(rng_seed)
    hist = Counter()
    draws = []
    for i in range(64):
        sample = sorted(rng.choice(tasks, size=12, replace=False).tolist())
        episodes = {task: int(rng.choice(sorted(dataset[task]))) for task in sample}
        avg = np.mean([dataset[t][ep] for t,ep in episodes.items()], axis=0)
        best = solve_schedule(avg, **bank['constraints'])
        mask = np.asarray(best['mask'])
        relocations, remainder = divmod(int(np.sum(official!=mask)), 2)
        assert best['optimal_within_solver_tolerances'] and remainder == 0
        hist[relocations] += 1
        draws.append(dict(episodes=episodes, relocations=relocations,
                          change_cells=np.argwhere(mask!=official).tolist(),
                          gain_over_reference=best['unweighted_score'] - mask_score(avg,official)))
    evidence = dict(seed=rng_seed, draws=draws, relocations=dict(sorted(hist.items())),
                    conditions='12 of the 50 tasks, 1 of 8 episodes per task, all 3 states per episode',
                    constraints=bank['constraints'])
    (ROOT/'episodes.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print('36-state calibration draws:',dict(sorted(hist.items())),flush=True)


if __name__ == '__main__':
    main()
