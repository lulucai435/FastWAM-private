"""Offline grouped instance audit using the unchanged existing d29 lookup rule."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from calibrate_token_dispersion import MIN_ACCEPTED, SUITES, allocate, fit_table, write_csv


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def rho(a, b):
    if len(a) < 2 or len(set(a)) < 2 or len(set(b)) < 2:
        return None
    return float(spearmanr(a, b).statistic)


def distribution(values, prefix):
    a = np.asarray(values, float)
    return {prefix+'mean': float(a.mean()), prefix+'median': float(np.median(a)),
            prefix+'p25': float(np.percentile(a, 25)), prefix+'p75': float(np.percentile(a, 75)),
            prefix+'min': float(a.min()), prefix+'max': float(a.max()), prefix+'std': float(a.std(ddof=0))}


def allocation_metrics(rows):
    n = [int(r['nhat']) for r in rows]
    y = [int(r['nstar']) for r in rows]
    scores = [float(r['score']) for r in rows]
    difference = np.asarray(n)-np.asarray(y)
    result = {'states': len(rows), 'episodes': len({(r['suite'], int(r['task_id']), int(r['episode_id'])) for r in rows}),
              'tasks': len({(r['suite'], int(r['task_id'])) for r in rows}),
              **distribution(n, 'nhat_'), 'mean_d29': float(np.mean(scores)), 'mean_nstar': float(np.mean(y)),
              'theoretical_nfe_reduction': float(1-np.mean(n)/10),
              'rho_d29_nstar': rho(scores, y), 'rho_nhat_nstar': rho(n, y),
              'difference_mean': float(difference.mean()), 'difference_median': float(np.median(difference)),
              'difference_mae': float(np.abs(difference).mean()), 'exact_rate': float(np.mean(difference==0)),
              'under_rate_secondary': float(np.mean(difference<0)), 'over_rate_secondary': float(np.mean(difference>0))}
    result.update({f'nhat_count_{k}': n.count(k) for k in range(1, 11)})
    result.update({f'difference_count_{k}': int(np.sum(difference==k)) for k in range(-9, 10)})
    return result


def load_verified(raw):
    rows = read_csv(raw/'states.csv')
    inventory = {r['state_id']: r for r in json.loads((raw/'primary_inventory.json').read_text())}
    assert len(rows) == len(inventory) == len({r['state_id'] for r in rows}) == 550
    assert {r['state_id'] for r in rows} == set(inventory)
    expected_episodes = {(s,t,e) for s in SUITES for t in range(3) for e in range(3)}
    assert {(r['suite'],int(r['task_id']),int(r['episode_id'])) for r in rows} == expected_episodes
    marker = json.loads((raw/'RAW_COMPLETE.json').read_text())
    assert marker['states']==550 and marker['primary_delta']==.01
    assert marker['oracle_sweep_rerun'] is False and marker['environment_execution'] is False
    for row in rows:
        original = inventory[row['state_id']]
        for key in ('suite','task_id','episode_id','chunk','nstar'):
            assert str(row[key]) == str(original[key])
        meta = json.loads((raw/'metadata'/(row['state_id']+'.json')).read_text())
        assert float(row['score']) == meta['row']['score'] and np.isfinite(float(row['score']))
        assert meta['actual_action_nfe']==1 and meta['sigma']==1 and not meta['oracle_sweep_rerun']
        for key in ('episode_sha256','observation_sha256','noise_hash'):
            assert meta[key] == original[key]
    return rows


def build_frozen(rows, output):
    """Finish all three score-only held-out files before evaluation starts."""
    splits, tables, predictions = [], {}, []
    for held in range(3):
        fold = f'I{held}'
        cal = [r for r in rows if int(r['episode_id']) != held]
        test = [r for r in rows if int(r['episode_id']) == held]
        episode_keys = lambda rs: sorted({(r['suite'],int(r['task_id']),int(r['episode_id'])) for r in rs})
        split = {'fold': fold, 'held_instance_id': held, 'calibration_episodes': episode_keys(cal),
                 'heldout_episodes': episode_keys(test), 'calibration_state_ids': [r['state_id'] for r in cal],
                 'heldout_state_ids': [r['state_id'] for r in test], 'calibration_states': len(cal), 'heldout_states': len(test)}
        assert len(split['calibration_episodes'])==24 and len(split['heldout_episodes'])==12
        assert not set(split['calibration_state_ids']) & set(split['heldout_state_ids'])
        splits.append(split)
        table = fit_table([float(r['score']) for r in cal], [int(r['nstar']) for r in cal], .9, MIN_ACCEPTED)
        payload = {'fold': fold, 'coverage_construction_parameter': .9, 'minimum_accepted': MIN_ACCEPTED,
                   'calibration_episodes': split['calibration_episodes'], 'calibration_state_ids': split['calibration_state_ids'],
                   'table': table}
        payload['sha256'] = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
        save_json(output/f'{fold}_mapping.json', payload)
        tables[fold] = table
        n = allocate([float(r['score']) for r in test], table)
        blind = [{k:r[k] for k in ('state_id','suite','task_id','episode_id','chunk','score')} |
                 {'fold': fold, 'nhat': int(value), 'mapping_sha256': payload['sha256']} for r,value in zip(test,n)]
        write_csv(output/f'{fold}_label_blind_predictions.csv', blind)
        predictions.extend(blind)
    save_json(output/'splits.json', {'instance_mapping': 'episode_id 0/1/2 directly equals rollout instance 0/1/2 for every task', 'folds': splits})
    save_json(output/'PREDICTIONS_FROZEN.json', {'stage': 'all_fold_predictions_saved_before_heldout_evaluation',
              'prediction_sha256': {f'I{i}': digest(output/f'I{i}_label_blind_predictions.csv') for i in range(3)},
              'states': len(predictions), 'full_reference_not_constructed_yet': True})
    return tables, predictions


def common_mapping_analysis(rows, tables, full, output):
    grid = sorted({float(r['score']) for r in rows})
    counts = Counter(float(r['score']) for r in rows)
    mapped = {name: allocate(grid, table) for name,table in {**tables,'full_reference':full}.items()}
    agreement = []
    for index,score in enumerate(grid):
        values = [int(mapped[f'I{i}'][index]) for i in range(3)]
        agreement.append({'score': score, 'observed_state_count': counts[score],
                          **{f'nhat_I{i}':values[i] for i in range(3)},
                          'nhat_full_reference': int(mapped['full_reference'][index]),
                          'spread': max(values)-min(values), 'three_way_exact': int(len(set(values))==1)})
    write_csv(output/'mapping_agreement.csv', agreement)
    spread = np.asarray([r['spread'] for r in agreement])
    summary = {'common_grid': 'unique union of observed scalar values, equally weighted', 'grid_values': len(grid),
               'states':len(rows), 'three_way_exact_rate': float(np.mean(spread==0)),
               'spread_eq0': float(np.mean(spread==0)), 'spread_le1': float(np.mean(spread<=1)),
               'spread_ge2': float(np.mean(spread>=2)), 'spread_ge3': float(np.mean(spread>=3)),
               'spread_mean':float(spread.mean()), 'spread_max':int(spread.max())}
    save_json(output/'mapping_agreement_summary.json', summary)
    pairs = []
    for a,b in [('I0','I1'),('I0','I2'),('I1','I2')]+[(f'I{i}','full_reference') for i in range(3)]:
        d = np.abs(mapped[a]-mapped[b])
        pairs.append({'mapping_a':a,'mapping_b':b,'grid_values':len(grid), 'mean_absolute_n_difference':float(d.mean()),
                      'max_absolute_n_difference':int(d.max()), 'exact_rate':float(np.mean(d==0)), 'within_one_rate':float(np.mean(d<=1))})
    write_csv(output/'mapping_pairwise_metrics.csv', pairs)
    stability = []
    for n in range(1,10):
        ts = [tables[f'I{i}'][n-1] for i in range(3)]
        finite = [t['theta'] for t in ts if t['status']=='enabled']
        stability.append({'n':n, **{f'theta_I{i}':ts[i]['theta'] for i in range(3)},
                          **{f'status_I{i}':ts[i]['status'] for i in range(3)}, 'enabled_fold_count':len(finite),
                          'mean_enabled':float(np.mean(finite)) if finite else None,
                          'std_enabled':float(np.std(finite)) if finite else None,
                          'range_enabled':float(np.ptp(finite)) if finite else None})
    write_csv(output/'threshold_stability.csv', stability)
    return mapped, grid, agreement, summary, pairs


def run(raw, output, expected_commit):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite populated analysis root: {output}')
    output.mkdir(parents=True, exist_ok=True)
    rows = load_verified(raw)
    source = Path(__file__).resolve()
    old_source = Path(__file__).resolve().parents[2]/'audit_runs/token_dispersion_calibration_20260915_v1/source/experiments/libero/calibrate_token_dispersion.py'
    current_builder = source.with_name('calibrate_token_dispersion.py')
    assert digest(old_source)==digest(current_builder), 'Existing threshold implementation changed'
    old_manifest = json.loads((raw.parent/'SOURCE_MANIFEST.json').read_text())
    assert old_manifest['base_commit']==expected_commit
    save_json(output/'PROVENANCE.json', {'base_commit':expected_commit, 'command':sys.argv,
              'input_root':str(raw.resolve()), 'input_states_sha256':digest(raw/'states.csv'),
              'input_inventory_sha256':digest(raw/'primary_inventory.json'), 'input_source_manifest':old_manifest,
              'source_hashes': {str(p):digest(p) for p in (source,current_builder,source.with_name('verify_d29_instance_consistency.py'))},
              'no_new_gpu_forward':True, 'no_oracle_sweep':True, 'no_policy_rollout':True,
              'no_model_or_scheduler_changes':True, 'population_std_ddof':0, 'quantile_method':'linear',
              'minimum_accepted_unchanged':MIN_ACCEPTED, 'coverage_parameter_unchanged':.9})
    tables, blind = build_frozen(rows, output)
    # Predictions and fold mappings are now durable; only here join test labels.
    labels = {r['state_id']:int(r['nstar']) for r in rows}
    predictions = [r|{'nstar':labels[r['state_id']], 'nhat_minus_nstar':int(r['nhat'])-labels[r['state_id']]} for r in blind]
    assert len(predictions)==len({r['state_id'] for r in predictions})==550
    write_csv(output/'heldout_predictions.csv', predictions)
    fold_metrics = [{'fold':f'I{i}',**allocation_metrics([r for r in predictions if r['fold']==f'I{i}'])} for i in range(3)]
    write_csv(output/'fold_metrics.csv', fold_metrics)
    episodes = []
    task_correlations = []
    task_consistency = []
    for suite in SUITES:
        for task in range(3):
            all_task = [r for r in predictions if r['suite']==suite and int(r['task_id'])==task]
            for fold in ['all_oof','I0','I1','I2']:
                rs = all_task if fold=='all_oof' else [r for r in all_task if r['fold']==fold]
                task_correlations.append({'scope':fold,'suite':suite,'task_id':task,'states':len(rs),
                                          'rho_d29_nstar':rho([float(r['score']) for r in rs],[int(r['nstar']) for r in rs]),
                                          'rho_nhat_nstar':rho([int(r['nhat']) for r in rs],[int(r['nstar']) for r in rs])})
            task_episodes = []
            for instance in range(3):
                rs = [r for r in all_task if int(r['episode_id'])==instance]
                episode = {'suite':suite,'task_id':task,'instance_id':instance,'fold':f'I{instance}',**allocation_metrics(rs)}
                episodes.append(episode); task_episodes.append(episode)
            means = [r['nhat_mean'] for r in task_episodes]
            task_consistency.append({'suite':suite,'task_id':task,
                         **{f'mean_nhat_I{i}':task_episodes[i]['nhat_mean'] for i in range(3)},
                         **{f'mean_d29_I{i}':task_episodes[i]['mean_d29'] for i in range(3)},
                         **{f'mean_nstar_I{i}':task_episodes[i]['mean_nstar'] for i in range(3)},
                         'std_rollout_mean_nhat':float(np.std(means)), 'range_rollout_mean_nhat':float(np.ptp(means)),
                         'mean_rollout_mean_nhat':float(np.mean(means))})
    write_csv(output/'per_episode_metrics.csv', episodes)
    write_csv(output/'per_task_instance_consistency.csv', task_consistency)
    write_csv(output/'per_task_correlations.csv', task_correlations)
    correlations = []
    for scope in ['all_oof','I0','I1','I2']:
        rs = predictions if scope=='all_oof' else [r for r in predictions if r['fold']==scope]
        group = [r for r in task_correlations if r['scope']==scope]
        item = {'scope':scope, 'states':len(rs), 'global_rho_d29_nstar':rho([float(r['score']) for r in rs],[int(r['nstar']) for r in rs]),
                'global_rho_nhat_nstar':rho([int(r['nhat']) for r in rs],[int(r['nstar']) for r in rs])}
        for key in ['rho_d29_nstar','rho_nhat_nstar']:
            finite = [r[key] for r in group if r[key] is not None]
            item['task_macro_'+key] = float(np.mean(finite)) if finite else None
            item['defined_tasks_'+key] = len(finite)
        correlations.append(item)
    write_csv(output/'correlation_summary.csv', correlations)
    full = fit_table([float(r['score']) for r in rows], [int(r['nstar']) for r in rows], .9, MIN_ACCEPTED)
    save_json(output/'full_reference_mapping.json', {'name':'full_reference','reference_only_not_heldout':True,
              'coverage_construction_parameter':.9,'minimum_accepted':MIN_ACCEPTED,'episodes':36,'states':550,'table':full})
    write_csv(output/'threshold_tables.csv', [{'mapping':name,**t} for name,table in {**tables,'full_reference':full}.items() for t in table])
    mapped,grid,agreement,agreement_summary,pairs = common_mapping_analysis(rows,tables,full,output)
    lookup = {float(r['score']):r for r in agreement}
    localization = []
    for episode in episodes:
        rs = [r for r in predictions if r['suite']==episode['suite'] and int(r['task_id'])==episode['task_id'] and int(r['episode_id'])==episode['instance_id']]
        spreads = [lookup[float(r['score'])]['spread'] for r in rs]
        localization.append({'suite':episode['suite'],'task_id':episode['task_id'],'instance_id':episode['instance_id'],
                             'states':len(rs), 'spread_ge2_rate':float(np.mean(np.asarray(spreads)>=2)),
                             'spread_ge3_rate':float(np.mean(np.asarray(spreads)>=3)), 'mean_spread':float(np.mean(spreads))})
    write_csv(output/'mapping_disagreement_by_episode.csv',localization)
    summary = {'all_oof':allocation_metrics(predictions), 'episodes_equal_weighted':distribution([r['nhat_mean'] for r in episodes],'episode_mean_nhat_'),
               'tasks_equal_weighted': {'mean_std_rollout_means':float(np.mean([r['std_rollout_mean_nhat'] for r in task_consistency])),
               'mean_range_rollout_means':float(np.mean([r['range_rollout_mean_nhat'] for r in task_consistency])),
               'max_range_rollout_means':float(max(r['range_rollout_mean_nhat'] for r in task_consistency))},
               'mapping_agreement':agreement_summary}
    save_json(output/'SUMMARY.json',summary)
    plots(output,grid,mapped,fold_metrics,task_consistency)
    print(json.dumps({'output':str(output),'states':550,'episodes':36,'folds':fold_metrics,'summary':summary},indent=2))


def plots(output, grid, mapped, folds, tasks):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Explicit transition points and one-sided intervals preserve inclusive <= theta.
    transitions = []
    for path in list(output.glob('I?_mapping.json'))+[output/'full_reference_mapping.json']:
        transitions.extend(t['theta'] for t in json.loads(path.read_text())['table'][:-1] if t['status']=='enabled')
    x = np.unique([min(grid),max(grid)]+transitions+[np.nextafter(t,np.inf) for t in transitions])
    fig,ax = plt.subplots(figsize=(9,5))
    for name in ['I0','I1','I2','full_reference']:
        path = output/(f'{name}_mapping.json' if name!='full_reference' else 'full_reference_mapping.json')
        table = json.loads(path.read_text())['table']
        ax.step(x,allocate(x,table),where='post',label=name,linestyle='--' if name=='full_reference' else '-')
    ax.set(xlabel='token_dispersion_l29',ylabel='Predicted proper Nhat',yticks=range(1,11),title='Frozen mappings: rollout-instance calibration')
    ax.legend();fig.tight_layout();fig.savefig(output/'mapping_curves.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5));positions=np.arange(1,11)
    for i,row in enumerate(folds):
        ax.bar(positions+(i-1)*.25,[row[f'nhat_count_{n}']/row['states'] for n in positions],width=.25,label=row['fold'])
    ax.set(xlabel='Held-out Nhat',ylabel='Fraction of held-out states',xticks=positions);ax.legend();fig.tight_layout()
    fig.savefig(output/'nhat_distribution_by_fold.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5));positions=np.arange(12)
    for instance in range(3):
        ax.plot(positions,[r[f'mean_nhat_I{instance}'] for r in tasks],'o-',label=f'instance {instance} (OOF)')
    ax.set(ylabel='Mean held-out Nhat per rollout',xticks=positions,xticklabels=[r['suite'].removeprefix('libero_')+f"/{r['task_id']}" for r in tasks])
    ax.tick_params(axis='x',rotation=35);ax.legend();fig.tight_layout();fig.savefig(output/'per_task_instance_mean_nhat.png',dpi=170);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source-commit',required=True)
    args=parser.parse_args()
    run(args.raw,args.output,args.source_commit)
