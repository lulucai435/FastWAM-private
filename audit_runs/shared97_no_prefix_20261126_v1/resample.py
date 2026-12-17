"""Replay both previous 64-draw cohorts, freeing only the second-step prefix."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
CAL = HERE.parent / 'task_terminal97_all50_20261125_v1'
PREVIOUS = HERE.parent / 'shared97_stability_20261126_v1'
sys.path.insert(0, str(HERE.parent / 'acs_allocation_20261101_v1'))
from schedule_solver import mask_score, solve_schedule


def read(path):
    return json.loads(path.read_text())


def summarize_hist(items):
    return dict(sorted(Counter(items).items()))


def run_group(group):
    bank = read(CAL / 'SCHEDULES.json')
    fixed = np.asarray(bank['shared50']['mask'], dtype=bool)
    constraints = dict(bank['constraints'], prefix_layers=0)
    old = np.load(HERE.parent/'global_dynamic_cache_20261025_v1/similarity.npy', allow_pickle=False)
    new = np.load(CAL/'calibration/tables/shared50.npy', allow_pickle=False)
    old_mask, new_mask = [np.asarray(solve_schedule(table, **constraints)['mask'], dtype=bool) for table in [old,new]]
    ep_frames = {(ep['task'],ep['episode_index']):ep['frames']
                 for ep in read(CAL/'COHORT.json')['episodes'] if ep['split']=='calibration'}

    @lru_cache(None)
    def task_table(task):
        entry = bank['by_task'][task]
        path = CAL/entry['table']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['table_sha256']
        return np.load(path, allow_pickle=False)

    @lru_cache(None)
    def episode_table(task, ep):
        tables = []
        for frame in ep_frames[(task,ep)]:
            path = CAL/'calibration/states'/task/f'ep{ep:06d}_f{frame:04d}.npz'
            assert hashlib.sha256(path.read_bytes()).hexdigest() == read(path.with_suffix('.json'))['output_sha256']
            with np.load(path, allow_pickle=False) as z:
                tables.append(z['cosine'].astype(np.float64))
        assert len(tables)==3
        return np.mean(tables,axis=0)

    previous = read(PREVIOUS / f'{group}.json')
    draws = previous['draws' if group=='episodes' else 'samples']
    rows = []
    for index, draw in enumerate(draws):
        if group == 'episodes':
            table = np.mean([episode_table(task,ep) for task,ep in draw['episodes'].items()],axis=0)
            diff = np.array(draw['change_cells'],dtype=int).reshape(-1,2)
            reported_gain = draw['gain_over_reference']
        else:
            table = np.mean([task_table(task) for task in draw['task_names']],axis=0)
            diff = np.array(draw['moved_in']+draw['moved_out'],dtype=int).reshape(-1,2)-1
            reported_gain = draw['score_subset_optimal']-draw['score_subset_using_shared50']
        prefix3 = fixed.copy()
        prefix3[tuple(diff.T)] = ~prefix3[tuple(diff.T)]
        np.testing.assert_allclose(mask_score(table,prefix3)-mask_score(table,fixed),reported_gain,rtol=0,atol=1e-10)
        best = solve_schedule(table,**constraints)
        assert best['optimal_within_solver_tolerances'] and best['status']==0
        mask = np.asarray(best['mask'],dtype=bool)
        assert mask.shape==(10,30) and (~mask).sum()==97
        overlap = lambda other: int((~mask & ~other).sum())
        gain = mask_score(table,mask)-mask_score(table,prefix3)
        assert gain >= -1e-9
        rows.append(dict(draw_index=index,overlap_new50=overlap(new_mask),overlap_old12=overlap(old_mask),
                         overlap_paired_prefix3=overlap(prefix3),overlap_paired_prefix3_to_prefix3_shared50=int((~prefix3 & ~fixed).sum()),
                         second_step_layers=(np.flatnonzero(~mask[1])+1).tolist(), paired_score_gain=gain,
                         mip_gap=best['mip_gap'],changes_from_new50=(np.argwhere(mask!=new_mask)+1).tolist()))
        if len(rows)%16 == 0:
            print(group, len(rows), flush=True)
    keys = ['overlap_new50','overlap_old12','overlap_paired_prefix3','overlap_paired_prefix3_to_prefix3_shared50']
    summary = {f'{k}_hist':summarize_hist([r[k] for r in rows]) for k in keys}
    summary['second_step_layer_sets_hist'] = summarize_hist(','.join(map(str,r['second_step_layers'])) for r in rows)
    gains = [r['paired_score_gain'] for r in rows]
    summary['paired_score_gain_min_mean_max'] = [min(gains),np.mean(gains),max(gains)]
    summary['second_step_counts_hist'] = summarize_hist(len(r['second_step_layers']) for r in rows)
    summary['unique_masks'] = len({tuple(map(tuple,r['changes_from_new50'])) for r in rows})
    return group,dict(source_draws=str((PREVIOUS / f'{group}.json').relative_to(HERE.parent)),
                      source_sha256=hashlib.sha256((PREVIOUS / f'{group}.json').read_bytes()).hexdigest(),
                      summary=summary,draws=rows)


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        output = dict(pool.map(run_group, ['episodes','subsets']))
    output['settings'] = dict(constraints=dict(read(CAL/'SCHEDULES.json')['constraints'],prefix_layers=0),
                              coordinates='one-based step, layer',overlap='shared refreshes out of 97',
                              draw_index='zero-based source JSON row in original order')
    (HERE/'resample.json').write_text(json.dumps(output,indent=2)+'\n')
    for key in ['episodes','subsets']:
        print(key,output[key]['summary'])
