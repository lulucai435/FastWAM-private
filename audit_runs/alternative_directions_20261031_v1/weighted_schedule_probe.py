"""Calibration-only CPU probe; never executes a model or changes a sealed mask."""
import ast
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
BASE = REPO / 'audit_runs/global_dynamic_cache_20261025_v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def functions_from(path, names, scope):
    # Load only the specified pure functions; do not import a sealed run module.
    tree = ast.parse(Path(path).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)


def main():
    prior = json.loads((BASE/'SCHEDULES.json').read_text())
    assert sha(BASE/'similarity.npy') == prior['similarity_sha256']
    sim = np.load(BASE/'similarity.npy')
    scope = dict(np=np, Fraction=Fraction)
    protocol = REPO/'audit_runs/action_residual_acs_20261019_v1/protocol.py'
    functions_from(protocol, ['validate_mask', 'schedule_score', 'optimal_updates'], scope)
    functions_from(BASE/'prepare.py', ['quotas', 'solve'], scope)
    diagnostics = json.loads((ROOT/'CPU_DIAGNOSTICS.json').read_text())
    delta = np.abs(diagnostics['schedules']['5.0']['torch.bfloat16']['deltas'])
    rows = []
    for budget in (50, 60, 65, 75):
        old = np.asarray(prior['budgets'][str(budget)]['mask'], dtype=bool)
        for power in (0, 1, 2):
            weights = delta**power
            weights /= weights.mean()
            weighted_sim = sim*weights[None, None, :]
            mask, repairs = scope['solve'](weighted_sim, budget)
            assert np.array_equal((~mask).sum(0), (~old).sum(0))
            if power == 0:
                assert np.array_equal(mask, old), 'Baseline reproduction failed'
            rows.append(dict(budget_label=budget, delta_power=power,
                fresh_calls=int((~mask).sum()), fresh_by_step=(~mask).sum(1).tolist(),
                fresh_by_layer=(~mask).sum(0).tolist(),
                last_skipped_layers_zero_based=np.flatnonzero(mask[-1]).tolist(),
                terminal_layer2_fresh=bool(not mask[-1,2]),
                changed_sites=int((mask != old).sum()), empty_step_repairs=repairs,
                mask=mask.tolist()))
        if budget == 75:
            assert np.array_equal((~old).sum(0)[:3], [3, 3, 3])
    files = [BASE/'SCHEDULES.json', BASE/'similarity.npy', BASE/'prepare.py', protocol,
             ROOT/'CPU_DIAGNOSTICS.json', Path(__file__)]
    result = dict(scope='Same calibration similarity table and original per-layer quotas; weights alter only target-step objective. No predicted or measured action error, SR, or latency.',
                  baseline_reproduced_exactly=True,
                  weighting='sim[layer, anchor, target] * normalized(abs(delta[target]) ** power)',
                  rows=rows, source_sha256={str(p):sha(p) for p in files})
    (ROOT/'WEIGHTED_SCHEDULE_PROBE.json').write_text(json.dumps(result, indent=2)+'\n')
    for row in rows:
        print(json.dumps({k:v for k,v in row.items() if k not in ('mask','empty_step_repairs')}))


if __name__ == '__main__':
    main()
