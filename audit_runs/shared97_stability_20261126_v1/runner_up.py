"""Optimize the original 97-refresh problem after excluding the common winning mask."""

import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
from scipy.optimize import LinearConstraint, milp
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent
sys.path.insert(0, str(AUDITS/'acs_allocation_20261101_v1'))
import schedule_solver as solver


def positions(changed):
    return [{'denoising_step': int(t) + 1, 'layer': int(l) + 1} for t, l in np.argwhere(changed)]


def solve_after_exclusion(path, mask):
    sim = np.load(path, allow_pickle=False)
    reference_score = solver.mask_score(sim, mask)
    offset = 0
    excluded = []
    for layer in range(sim.shape[0]):
        mandatory = (0, 1, 9) if layer < 3 else (0, 9)
        patterns = solver.enumerate_patterns(sim[layer], mandatory=mandatory)
        updates = tuple(np.flatnonzero(~mask[:, layer]))
        column = next(i for i, p in enumerate(patterns) if p.updates == updates)
        excluded.append(offset + column)
        offset += len(patterns)
    # The original MILP requires exactly one pattern per layer. A genuinely
    # different schedule may keep at most 29 of these exact 30 patterns.
    row = csr_matrix((np.ones(len(excluded)), (np.zeros(len(excluded), dtype=int), excluded)), shape=(1, offset))
    exclusion = LinearConstraint(row, -np.inf, len(excluded) - 1)

    def milp_with_exclusion(objective, **kwargs):
        assert len(objective) == offset
        kwargs['constraints'] = (kwargs['constraints'], exclusion)
        return milp(objective, **kwargs)

    # Reuse exactly the solver's objective, pattern ordering and feasibility
    # constraints; add the single row only for this call.
    with patch.object(solver, 'milp', milp_with_exclusion):
        result = solver.solve_schedule(sim, 97, terminal_anchor=True)
    alternative_mask = np.asarray(result['mask'], dtype=bool)
    assert not np.array_equal(alternative_mask, mask)
    assert result['optimal_within_solver_tolerances'] and result['mip_gap'] == 0.0
    assert result['proxy_upper_bound'] < reference_score - 1e-9
    return dict(source=str(path.relative_to(AUDITS)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                reference_score=reference_score, alternative_score=result['unweighted_score'],
                reference_minus_alternative=reference_score - result['unweighted_score'],
                upper_bound_on_alternative=result['proxy_upper_bound'], mip_gap=result['mip_gap'],
                max_feasibility_residual=result['max_feasibility_residual'],
                removed_refreshes_1based=positions(~mask & alternative_mask),
                added_refreshes_1based=positions(mask & ~alternative_mask))


def main():
    old = json.loads((AUDITS/'dynamic50_10scenes_20261126_v1/SCHEDULES.json').read_text())['arms']
    mask = np.asarray(next(row['mask'] for row in old if row['calls'] == 97))
    new = json.loads((AUDITS/'acs50_10scenes_20261126_v1/SCHEDULES.json').read_text())['shared50']['mask']
    assert np.array_equal(mask, new) and mask.shape == (10, 30) and (~mask).sum() == 97
    sources = {'old_12_tasks_36_states': AUDITS/'global_dynamic_cache_20261025_v1/similarity.npy',
               'new_50_tasks_1200_states': AUDITS/'task_terminal97_all50_20261125_v1/calibration/tables/shared50.npy'}
    output = {key: solve_after_exclusion(path, mask) for key, path in sources.items()}
    output['score_units'] = 'Sum of 30 x 10 residual-cosine similarity terms. Maximum 300.'
    output['indexing'] = 'Denoising step and action-network layer are 1-based.'
    output['solver_sha256'] = hashlib.sha256(Path(solver.__file__).read_bytes()).hexdigest()
    text = json.dumps(output, indent=2, ensure_ascii=False) + '\n'
    (ROOT/'runner_up.json').write_text(text)
    print(text, end='')


if __name__ == '__main__':
    main()
