"""Repeated 12-task calibration on the existing 50-task pool; no rollout data used."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from collections import Counter

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'task_terminal97_all50_20261125_v1'
sys.path.insert(0, str(HERE.parent / 'acs_allocation_20261101_v1'))
from schedule_solver import mask_score, solve_schedule

SEED, N_DRAWS = 20261126, 64


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coordinates(selection):
    return [(int(step + 1), int(layer + 1)) for step, layer in np.argwhere(selection)]


def main():
    bank = read(SOURCE / 'SCHEDULES.json')
    design = read(SOURCE / 'closed_loop/PROTOCOL.json')
    tasks = design['tasks']
    assert len(tasks) == len(set(tasks)) == 50
    shared_mask = np.asarray(bank['shared50']['mask'], dtype=bool)

    def table(entry):
        path = SOURCE / entry['table']
        assert digest(path) == entry['table_sha256']
        return np.load(path, allow_pickle=False)

    tables = np.stack([table(bank['by_task'][name]) for name in tasks])
    shared = table(bank['shared50'])
    np.testing.assert_array_equal(tables.mean(axis=0), shared)
    def solve(names):
        sample = tables[[tasks.index(name) for name in names]].mean(axis=0)
        solved = solve_schedule(sample, **bank['constraints'])
        assert solved['optimal_within_solver_tolerances'] and solved['status'] == 0
        mask = np.asarray(solved['mask'], dtype=bool)
        assert mask.shape == (10, 30) and (~mask).sum() == 97
        moved_in = coordinates(shared_mask & ~mask)
        moved_out = coordinates(~shared_mask & mask)
        assert len(moved_in) == len(moved_out)
        sample_best = mask_score(sample, mask)
        sample_shared = mask_score(sample, shared_mask)
        assert abs(sample_best - solved['unweighted_score']) < 1e-9
        assert sample_best >= sample_shared - 1e-9
        return mask, dict(task_names=names, relocated=len(moved_in), moved_in=moved_in, moved_out=moved_out,
                          score_subset_optimal=sample_best, score_subset_using_shared50=sample_shared,
                          score_all50_using_subset_mask=mask_score(shared,mask),
                          optimality_status=solved['status'], reported_mip_gap=solved['mip_gap'],
                          absolute_gap_bound=solved['proxy_absolute_gap'])

    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = []
    counts = np.zeros((10, 30), dtype=int)
    seen = set()
    mask_hist = Counter()
    score_all = mask_score(shared, shared_mask)
    start = time.monotonic()
    legacy = sorted(design['legacy_tasks'])
    assert len(legacy) == 12
    _, legacy_result = solve(legacy)
    complement = sorted(set(tasks) - set(legacy))
    assert len(complement) == 38
    _, complement_result = solve(complement)
    print('legacy_12_relocations', legacy_result['relocated'], flush=True)
    while len(draws) < N_DRAWS:
        indices = tuple(sorted(rng.choice(len(tasks), size=12, replace=False).tolist()))
        if indices in seen:
            continue
        seen.add(indices)
        mask, row = solve([tasks[i] for i in indices])
        draws.append(row)
        mask_hist[mask.tobytes()] += 1
        counts += ~mask
        if len(draws) in (1, 16, 32, N_DRAWS):
            print('draws', len(draws), 'relocations', sorted(Counter(x['relocated'] for x in draws).items()),
                  'elapsed_s', round(time.monotonic()-start, 1), flush=True)
    histogram = Counter(row['relocated'] for row in draws)
    result = dict(seed=SEED, random_generator='numpy.PCG64', draws=N_DRAWS, tasks_per_draw=12,
                  sample_unit='task, equal weights, no replacement within a draw; all 8 episodes and 24 states per task',
                  coordinate_order='(denoising step, layer), both 1-based', constraints=bank['constraints'],
                  task_bank_sha256=digest(SOURCE/'SCHEDULES.json'), numpy_version=np.__version__,
                  score_all50_optimal=score_all, historical_12_tasks_on_current_data=legacy_result,
                  other_38_tasks_on_current_data=complement_result,
                  exact_matches=histogram[0], relocation_histogram=dict(sorted(histogram.items())),
                  unique_masks=len(mask_hist), largest_mask_multiplicities=sorted(mask_hist.values(), reverse=True),
                  min_overlap=97-max(histogram), mean_overlap=97-np.mean([r['relocated'] for r in draws]),
                  always_refreshed=int((counts==N_DRAWS).sum()), sometimes_refreshed=int(((counts>0)&(counts<N_DRAWS)).sum()),
                  refresh_frequency_counts=counts.tolist(), samples=draws)
    (HERE/'subsets.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
