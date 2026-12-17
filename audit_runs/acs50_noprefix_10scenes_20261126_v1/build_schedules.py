"""Solve the shared and task-specific 97-refresh schedules for the closed-loop ablation."""
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

OUT = Path(__file__).resolve().parent
CAL = OUT.parent / 'task_terminal97_all50_20261125_v1'
AUDIT = OUT.parent / 'shared97_no_prefix_20261126_v1'
SOLVER = OUT.parent / 'acs_allocation_20261101_v1' / 'schedule_solver.py'
sys.path.insert(0, str(SOLVER.parent))
from schedule_solver import mask_score, solve_schedule


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def solve(entry, constraints):
    path = CAL / entry['table']
    receipt = path.with_suffix('.json')
    assert sha(path) == entry['table_sha256'] == read(receipt)['table_sha256']
    assert sha(receipt) == entry['table_receipt_sha256']
    table = np.load(path, allow_pickle=False)
    result = solve_schedule(table, **constraints)
    mask = np.asarray(result['mask'])
    assert mask.dtype == bool and mask.shape == (10, 30)
    assert (~mask).sum() == 97 and not mask[[0, 9]].any() and not mask.all(axis=1).any()
    assert result['prefix_layers'] == 0 and result['optimal_within_solver_tolerances']
    assert result['mip_gap'] == 0 and abs(mask_score(table, mask) - result['unweighted_score']) < 1e-8
    mask_hash = hashlib.sha256(json.dumps(result['mask'], separators=(',', ':')).encode()).hexdigest()
    result.update(mask_sha256=mask_hash, table=os.path.relpath(path, OUT),
                  table_sha256=entry['table_sha256'], table_receipt_sha256=entry['table_receipt_sha256'])
    return result


def main():
    source = CAL / 'SCHEDULES.json'
    bank = read(source)
    certificate = read(CAL / 'CALIBRATION_COMPLETE.json')
    evidence = read(AUDIT / 'tasks.json')
    assert sha(source) == certificate['schedules_sha256'] == evidence['source_bank_sha256']
    assert len(bank['by_task']) == certificate['task_tables'] == 50
    assert certificate['episodes'] == 400 and certificate['states'] == 1200
    constraints = dict(bank['constraints'], prefix_layers=0)
    assert constraints == evidence['constraints']
    shared = solve(bank['shared50'], constraints)
    assert shared['mask'] == read(AUDIT / 'comparison.json')['new50']['mask']
    by_task = {}
    for task, entry in sorted(bank['by_task'].items()):
        result = solve(entry, constraints)
        assert result['selected_pattern_bits'] == evidence['by_task'][task]['selected_pattern_bits']
        by_task[task] = result
    provenance = dict(source_bank=os.path.relpath(source, OUT), source_bank_sha256=sha(source),
                      calibration_protocol_sha256=bank['protocol_sha256'],
                      calibration_runtime_sha256=bank['runtime_sha256'], cohort_sha256=bank['cohort_sha256'],
                      calibration_inputs_sha256=bank['inputs_sha256'], solver_sha256=sha(SOLVER),
                      calibration_states=certificate['states'], calibration_episodes=certificate['episodes'])
    output = dict(constraints=constraints, calibration=provenance, shared50=shared, by_task=by_task)
    path = OUT / 'SCHEDULES.json'
    if path.exists():
        if read(path) != output:
            raise ValueError(f'Existing schedules differ from the recomputed bank: {path}')
    else:
        tmp = path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
        tmp.replace(path)
    print(f'{path}: {sha(path)}, shared mask {shared["mask_sha256"]}, {len(by_task)} task schedules')


if __name__ == '__main__':
    main()
