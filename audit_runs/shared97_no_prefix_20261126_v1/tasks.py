"""Repeat the fixed-97 optimization for each task and the 38 expansion tasks."""
import hashlib
import json
import os
from pathlib import Path
import sys

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / 'task_terminal97_all50_20261125_v1'
sys.path.insert(0, str(OUT.parent / 'acs_allocation_20261101_v1'))
from schedule_solver import mask_score, solve_schedule


def load_table(entry):
    path = SOURCE / entry['table']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['table_sha256']
    return np.load(path, allow_pickle=False)


def compare(table, constraints, reference, original):
    result = solve_schedule(table, **constraints)
    mask = np.asarray(result['mask'])
    assert result['optimal_within_solver_tolerances'] and not mask[[0, -1]].any()
    assert (~mask).sum() == 97 and (~mask).any(axis=1).all()
    assert result['unweighted_score'] + 1e-8 >= mask_score(table, original)
    record = dict(second_step_layers=(np.flatnonzero(~mask[1]) + 1).tolist(),
                  calls_per_step=result['calls_per_step'],
                  relocations_vs_shared50_no_prefix=int(np.count_nonzero(mask != reference) // 2),
                  relocations_vs_own_prefix=int(np.count_nonzero(mask != original) // 2),
                  score_with_prefix=mask_score(table, original),
                  score_no_prefix=result['unweighted_score'], mip_gap=result['mip_gap'],
                  selected_pattern_bits=result['selected_pattern_bits'])
    return record


def main():
    bank = json.loads((SOURCE / 'SCHEDULES.json').read_text())
    protocol = json.loads((SOURCE / 'closed_loop' / 'PROTOCOL.json').read_text())
    tasks = bank['by_task']
    expansion = protocol['expansion_tasks']
    assert len(tasks) == 50 and len(expansion) == 38
    assert set(expansion) == tasks.keys() - set(protocol['legacy_tasks'])
    tables = {name: load_table(entry) for name, entry in tasks.items()}
    constraints = dict(bank['constraints'], prefix_layers=0)
    shared_table = load_table(bank['shared50'])
    assert np.allclose(shared_table, np.mean(list(tables.values()), axis=0), atol=1e-12, rtol=0)
    shared_mask = np.asarray(solve_schedule(shared_table, **constraints)['mask'])
    subset = np.mean([tables[name] for name in expansion], axis=0)
    subset_prefix = np.asarray(solve_schedule(subset, **bank['constraints'])['mask'])
    disjoint = compare(subset, constraints, shared_mask, subset_prefix)
    old_shared = np.asarray(bank['shared50']['mask'])
    disjoint['relocations_vs_shared50_with_prefix_before_relaxation'] = int(np.count_nonzero(subset_prefix != old_shared) // 2)
    records = {name: compare(tables[name], constraints, shared_mask, np.asarray(tasks[name]['mask']))
               for name in sorted(tasks)}
    summary = dict(step2_layer_task_counts={layer: sum(layer in r['second_step_layers'] for r in records.values()) for layer in range(1, 31)},
                   step2_layer_count_distribution={n: sum(len(r['second_step_layers']) == n for r in records.values())
                                                   for n in sorted({len(r['second_step_layers']) for r in records.values()})},
                   all_first_three=[name for name, r in records.items() if {1, 2, 3}.issubset(r['second_step_layers'])],
                   exact_shared50_matches=[name for name, r in records.items() if r['relocations_vs_shared50_no_prefix'] == 0],
                   with_prefix_exact_shared50_matches=[name for name, entry in tasks.items() if np.array_equal(old_shared, entry['mask'])])
    output = dict(constraints=constraints, source_schedule_bank=str((SOURCE/'SCHEDULES.json').relative_to(OUT.parent.parent)),
                  source_bank_sha256=hashlib.sha256((SOURCE/'SCHEDULES.json').read_bytes()).hexdigest(),
                  indexing='1-based layers and steps; bit 0 of each layer pattern is denoising step 1',
                  disjoint38_tasks=expansion, disjoint38=disjoint, summary=summary, by_task=records)
    (OUT / 'tasks.json').write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(summary))
    print(json.dumps(disjoint))


if __name__ == '__main__':
    main()
