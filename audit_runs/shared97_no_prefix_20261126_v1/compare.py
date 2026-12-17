"""Compare the shared schedules before and after removing the second-step prefix."""
from pathlib import Path
import json
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent
sys.path.insert(0, str(AUDITS / 'acs_allocation_20261101_v1'))
from schedule_solver import mask_score, solve_schedule


def read(path):
    return json.loads(path.read_text())


def changes(before, after):
    removed = np.argwhere(~before & after) + 1
    added = np.argwhere(before & ~after) + 1
    assert len(removed) == len(added)
    return dict(relocations=len(removed), removed=removed.tolist(), added=added.tolist())


def main():
    calibration = AUDITS / 'task_terminal97_all50_20261125_v1'
    bank = read(calibration/'SCHEDULES.json')
    old = AUDITS/'terminal97_prefix_ablation_20261121_v1'
    archive = {v['name']:np.asarray(v['mask']) for v in read(old/'SCHEDULES.json')['arms']}
    fixed = archive['terminal_plain_b97']
    assert np.array_equal(fixed,bank['shared50']['mask'])
    constraints=dict(bank['constraints'],prefix_layers=0)
    tables = {'old12': np.load(AUDITS/'global_dynamic_cache_20261025_v1/similarity.npy'),
              'new50': np.load(calibration/'calibration/tables/shared50.npy')}
    masks = {}
    results = dict(constraints=constraints, indexing='1-based [denoising step, layer]')
    for label,table in tables.items():
        solved=solve_schedule(table, **constraints)
        mask=np.asarray(solved['mask'])
        assert solved['optimal_within_solver_tolerances'] and (~mask).sum()==97 and not mask.all(axis=1).any()
        masks[label]=mask
        results[label]=dict(calls_per_step=solved['calls_per_step'],second_step_layers=(np.flatnonzero(~mask[1])+1).tolist(),
                            fixed_prefix_score=mask_score(table,fixed), unconstrained_prefix_score=mask_score(table,mask),
                            changes_from_fixed_prefix=changes(fixed,mask),mask=mask.tolist(),mip_gap=solved['mip_gap'])
    assert np.array_equal(masks['old12'],archive['terminal97_no_prefix'])
    results['old12_to_new50_no_prefix'] = changes(masks['old12'],masks['new50'])
    for label,table in tables.items():
        results[label]['scores_of_no_prefix_masks']={k:mask_score(table,v) for k,v in masks.items()}
    (ROOT/'comparison.json').write_text(json.dumps(results,indent=2)+'\n')
    for label in tables:
        print(label,{k:v for k,v in results[label].items() if k!='mask'})
    print(results['old12_to_new50_no_prefix'])


if __name__=='__main__':
    main()
