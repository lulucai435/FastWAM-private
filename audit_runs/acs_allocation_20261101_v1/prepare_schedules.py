"""Choose schedules using the original calibration table, never evaluation labels."""
import importlib.util
import time

import numpy as np

from experiment_io import ROOT, read, sha, write
from schedule_solver import solve_schedule

CLIFF = ROOT.parent / 'cache_cliff_20261029_v1'
LEGACY = ROOT.parent / 'global_dynamic_cache_20261025_v1'
ALTERNATIVE = ROOT.parent / 'alternative_directions_20261031_v1'


def load_cliff_functions():
    spec = importlib.util.spec_from_file_location('frozen_cliff_schedule_functions', CLIFF / 'schedules.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    assert not (ROOT / 'SCHEDULES.json').exists(), 'Do not overwrite a prepared candidate bank'
    assert not (ROOT / 'MANIFEST.json').exists(), 'Experiment already sealed'
    cliff = load_cliff_functions()
    sim, original, provenance = cliff.load_calibration()
    frozen = read(CLIFF / 'SCHEDULES.json')
    assert sha(CLIFF / 'SCHEDULES.json') == read(CLIFF / 'MANIFEST.json')['files'][str(CLIFF / 'SCHEDULES.json')]
    old = {row['name']: row for row in frozen['arms']}
    diagnostics = read(ALTERNATIVE / 'CPU_DIAGNOSTICS.json')
    delta = np.abs(np.asarray(diagnostics['schedules']['5.0']['torch.bfloat16']['deltas'], dtype=np.float64))
    weights = delta / delta.mean()
    assert weights.shape == (10,) and np.isfinite(weights).all() and (weights > 0).all()
    arms = []

    def add(name, mask, family, **metadata):
        mask = cliff.validate_mask(np.asarray(mask, dtype=bool))
        row = dict(name=name, family=family, mask=mask.tolist(), calls=int((~mask).sum()),
                   mask_sha256=__import__('hashlib').sha256(mask.astype(np.uint8).tobytes()).hexdigest(),
                   updates_per_layer=(~mask).sum(0).tolist(), calls_per_step=(~mask).sum(1).tolist(),
                   calibration_score=cliff.mask_score(sim, mask),
                   weighted_calibration_score=cliff.mask_score(sim * weights[None, None, :], mask),
                   cache_dtype='bfloat16', **metadata)
        arms.append(row)
        return row

    for name in ('full', 'global50', 'global60', 'exchange1', 'restore1'):
        add(name, old[name]['mask'], 'frozen_reference', reference_bank=str(CLIFF / 'SCHEDULES.json'))
    add('global65', original['budgets']['65']['mask'], 'frozen_reference', reference_bank=str(LEGACY / 'SCHEDULES.json'))
    for nominal, calls in ((60, 138), (65, 124)):
        counts = cliff.quotas(nominal).astype(int).tolist()
        assert sum(counts) == calls
        for quota_mode in ('fixed', 'free'):
            for objective in ('plain', 'weighted'):
                name = f'q{quota_mode}_{objective}_b{calls}'
                started = time.monotonic()
                result = solve_schedule(sim, calls,
                    layer_counts=counts if quota_mode == 'fixed' else None,
                    step_weights=weights if objective == 'weighted' else None,
                    prefix_layers=3, require_step_coverage=True, terminal_anchor=False,
                    time_limit_seconds=120., require_optimal=True)
                row = add(name, result['mask'], 'factorial', quota_mode=quota_mode, objective=objective,
                          nominal_budget=nominal, solver=result, preparation_seconds=time.monotonic()-started)
                assert row['calls'] == calls
                if quota_mode == 'fixed':
                    assert row['updates_per_layer'] == counts
                print(name, row['calibration_score'], row['weighted_calibration_score'], flush=True)
        name = f'terminal_plain_b{calls}'
        result = solve_schedule(sim, calls, layer_counts=None, step_weights=None,
            prefix_layers=3, require_step_coverage=True, terminal_anchor=True,
            time_limit_seconds=120., require_optimal=True)
        row = add(name, result['mask'], 'terminal_anchor', quota_mode='free', objective='plain',
                  nominal_budget=nominal, solver=result)
        assert row['calls'] == calls and row['calls_per_step'][-1] == 30
        print(name, row['calibration_score'], flush=True)
    names = ('global50', 'global60', 'exchange1', 'qfixed_plain_b138', 'qfixed_weighted_b138',
             'qfree_plain_b138', 'qfree_weighted_b138')
    originals = {row['name']: row for row in arms}
    for parent in names:
        row = dict(originals[parent])
        row.update(name=parent+'_fp32', family='precision_control', cache_dtype='float32_delta', parent_arm=parent)
        arms.append(row)
    assert len(arms) == 23 and len({row['name'] for row in arms}) == 23
    seen = {}
    for row in arms:
        key = (row['mask_sha256'], row['cache_dtype'])
        row['duplicate_of'] = seen.get(key)
        seen.setdefault(key, row['name'])
    provenance['files'].update({str(p): sha(p) for p in
        (CLIFF/'MANIFEST.json', CLIFF/'SCHEDULES.json', CLIFF/'schedules.py',
         ALTERNATIVE/'CPU_DIAGNOSTICS.json', ROOT/'schedule_solver.py', __import__('pathlib').Path(__file__))})
    write(ROOT / 'SCHEDULES.json', dict(arms=arms, provenance=provenance,
        weights=weights.tolist(), deltas=delta.tolist(), primary_calls=138, secondary_calls=124,
        selection='Original36 calibration similarities only; no evaluation actions/errors/SR read.',
        optimality='MILP certificates concern the specified proxy and constraints within numerical tolerances; no SR optimality claim.',
        comparisons='Exact fixed/free quota x plain/integration-weighted objective, plus original greedy ACS and terminal anchors.',
        gpu_quality_results_available=False))
    print('PREPARED_SCHEDULES', len(arms), flush=True)


if __name__ == '__main__':
    main()
