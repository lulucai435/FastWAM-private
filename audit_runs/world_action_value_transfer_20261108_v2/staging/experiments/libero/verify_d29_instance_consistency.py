"""Independent read-only checks: no shared fitting, allocation or metric helpers."""
import argparse
import csv
import hashlib
import json
import math
import statistics as stats
from collections import Counter
from pathlib import Path


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ranks(values):
    result=[0.0]*len(values)
    order=sorted(range(len(values)),key=lambda i:values[i])
    start=0
    while start<len(values):
        end=start+1
        while end<len(values) and values[order[end]]==values[order[start]]:
            end+=1
        for i in order[start:end]:
            result[i]=(start+1+end)/2
        start=end
    return result


def rho(a,b):
    if len(a)<2 or len(set(a))<2 or len(set(b))<2:
        return None
    x,y=ranks(a),ranks(b)
    mx,my=stats.mean(x),stats.mean(y)
    return sum((v-mx)*(w-my) for v,w in zip(x,y))/math.sqrt(sum((v-mx)**2 for v in x)*sum((w-my)**2 for w in y))


def quantile(values,q):
    a=sorted(values); index=(len(a)-1)*q; lo=math.floor(index); hi=math.ceil(index)
    return a[lo]*(hi-index)+a[hi]*(index-lo) if lo!=hi else a[lo]


def distribution(values,prefix):
    return {prefix+'mean':stats.mean(values),prefix+'median':stats.median(values),
            prefix+'p25':quantile(values,.25),prefix+'p75':quantile(values,.75),
            prefix+'min':min(values),prefix+'max':max(values),prefix+'std':stats.pstdev(values)}


def metrics(rows):
    n=[int(r['nhat']) for r in rows];y=[int(r['nstar']) for r in rows];s=[float(r['score']) for r in rows]
    d=[a-b for a,b in zip(n,y)];count=len(rows)
    result={'states':count,'episodes':len({(r['suite'],int(r['task_id']),int(r['episode_id'])) for r in rows}),
            'tasks':len({(r['suite'],int(r['task_id'])) for r in rows}),**distribution(n,'nhat_'),
            'mean_d29':stats.mean(s),'mean_nstar':stats.mean(y),'theoretical_nfe_reduction':1-stats.mean(n)/10,
            'rho_d29_nstar':rho(s,y),'rho_nhat_nstar':rho(n,y),'difference_mean':stats.mean(d),
            'difference_median':stats.median(d),'difference_mae':stats.mean(abs(v) for v in d),
            'exact_rate':d.count(0)/count,'under_rate_secondary':sum(v<0 for v in d)/count,'over_rate_secondary':sum(v>0 for v in d)/count}
    result.update({f'nhat_count_{k}':n.count(k) for k in range(1,11)})
    result.update({f'difference_count_{k}':d.count(k) for k in range(-9,10)})
    return result


def check(saved,expected):
    for key,value in expected.items():
        if value is None:
            assert saved[key] in (None,''),(key,saved[key],value)
        elif isinstance(value,(int,float)):
            assert math.isclose(float(saved[key]),value,abs_tol=1e-11,rel_tol=1e-11),(key,saved[key],value)
        else:
            assert saved[key]==value,(key,saved[key],value)


def independent_table(cal,minimum):
    table=[]
    for n in range(1,10):
        acceptable=[]
        for score in sorted({float(r['score']) for r in cal}):
            accepted=[r for r in cal if float(r['score'])<=score]
            under=sum(int(r['nstar'])>n for r in accepted)
            if len(accepted)>=minimum and under<=len(accepted)/10+1e-12:
                acceptable.append((score,len(accepted),under))
        if acceptable:
            theta,count,under=acceptable[-1]
            table.append(dict(n=n,theta=theta,status='enabled',accepted=count,under_count=under,calibration_under_rate=under/count))
        else:
            table.append(dict(n=n,theta=None,status='disabled',accepted=0,under_count=0,calibration_under_rate=None))
    table.append(dict(n=10,theta='+inf',status='fallback',accepted=len(cal),under_count=0,calibration_under_rate=0))
    return table


def predict(score,table):
    return min(t['n'] for t in table if t['status']=='fallback' or (t['status']=='enabled' and score<=t['theta']))


def verify(raw,root):
    source=read(raw/'states.csv');source_by_id={r['state_id']:r for r in source}
    assert len(source)==len(source_by_id)==550
    provenance=json.loads((root/'PROVENANCE.json').read_text())
    assert provenance['input_states_sha256']==sha(raw/'states.csv')
    assert provenance['input_inventory_sha256']==sha(raw/'primary_inventory.json')
    for path,digest in provenance['source_hashes'].items():assert sha(Path(path))==digest
    for key in ('no_new_gpu_forward','no_oracle_sweep','no_policy_rollout','no_model_or_scheduler_changes'):assert provenance[key] is True
    split_file=json.loads((root/'splits.json').read_text());splits=split_file['folds']
    assert len(splits)==3
    tasks={(r['suite'],int(r['task_id'])) for r in source}; assert len(tasks)==12
    all_held=[];tables={};blind_by_id={}
    marker=json.loads((root/'PREDICTIONS_FROZEN.json').read_text())
    assert marker['full_reference_not_constructed_yet'] is True and marker['states']==550
    for split in splits:
        fold=split['fold'];held=int(fold[1]);cal=[r for r in source if int(r['episode_id'])!=held];test=[r for r in source if int(r['episode_id'])==held]
        cal_ep={(r['suite'],int(r['task_id']),int(r['episode_id'])) for r in cal};test_ep={(r['suite'],int(r['task_id']),int(r['episode_id'])) for r in test}
        assert len(cal_ep)==24 and len(test_ep)==12 and not cal_ep&test_ep
        assert set(map(tuple,split['calibration_episodes']))==cal_ep and set(map(tuple,split['heldout_episodes']))==test_ep
        for suite,task in tasks:
            assert sum(ep[:2]==(suite,task) for ep in cal_ep)==2
            assert sum(ep[:2]==(suite,task) for ep in test_ep)==1
        assert split['calibration_state_ids']==[r['state_id'] for r in cal]
        assert split['heldout_state_ids']==[r['state_id'] for r in test]
        assert not set(split['calibration_state_ids'])&set(split['heldout_state_ids'])
        assert split['calibration_states']==len(cal) and split['heldout_states']==len(test)
        all_held.extend(test_ep)
        payload=json.loads((root/f'{fold}_mapping.json').read_text());digest=payload.pop('sha256')
        assert hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()==digest
        assert payload['calibration_state_ids']==split['calibration_state_ids']
        assert payload['calibration_episodes']==split['calibration_episodes']
        assert payload['coverage_construction_parameter']==.9 and payload['minimum_accepted']==10
        expected=independent_table(cal,10);assert payload['table']==expected;tables[fold]=expected
        theta=[t['theta'] if t['status']=='enabled' else -math.inf for t in expected[:-1]]
        assert theta==sorted(theta)
        blind=read(root/f'{fold}_label_blind_predictions.csv'); assert len(blind)==len(test)
        assert marker['prediction_sha256'][fold]==sha(root/f'{fold}_label_blind_predictions.csv')
        assert {r['state_id'] for r in blind}=={r['state_id'] for r in test}
        for row in blind:
            assert 'nstar' not in row and 'nhat_minus_nstar' not in row
            assert row['fold']==fold and row['mapping_sha256']==digest
            assert int(row['nhat'])==predict(float(row['score']),expected)
            assert row['state_id'] not in blind_by_id;blind_by_id[row['state_id']]=row
    assert len(all_held)==len(set(all_held))==36 and set(blind_by_id)==set(source_by_id)
    pred=read(root/'heldout_predictions.csv');assert len(pred)==len({r['state_id'] for r in pred})==550
    for row in pred:
        original=source_by_id[row['state_id']];blind=blind_by_id[row['state_id']]
        for key in blind:assert row[key]==blind[key]
        for key in ('suite','task_id','episode_id','chunk','score','nstar'):assert row[key]==original[key]
        assert int(row['nhat_minus_nstar'])==int(row['nhat'])-int(row['nstar'])
    folds=read(root/'fold_metrics.csv');assert len(folds)==3
    for saved in folds:check(saved,metrics([r for r in pred if r['fold']==saved['fold']]))
    episodes=read(root/'per_episode_metrics.csv');assert len(episodes)==36
    for saved in episodes:
        rs=[r for r in pred if r['suite']==saved['suite'] and r['task_id']==saved['task_id'] and r['episode_id']==saved['instance_id']]
        check(saved,metrics(rs))
    task_consistency=read(root/'per_task_instance_consistency.csv');assert len(task_consistency)==12
    for saved in task_consistency:
        eps=sorted([r for r in episodes if r['suite']==saved['suite'] and r['task_id']==saved['task_id']],key=lambda r:int(r['instance_id']))
        means=[float(r['nhat_mean']) for r in eps]
        check(saved,{'std_rollout_mean_nhat':stats.pstdev(means),'range_rollout_mean_nhat':max(means)-min(means),'mean_rollout_mean_nhat':stats.mean(means)})
        for i,ep in enumerate(eps):check(saved,{f'mean_nhat_I{i}':float(ep['nhat_mean']),f'mean_d29_I{i}':float(ep['mean_d29']),f'mean_nstar_I{i}':float(ep['mean_nstar'])})
    task_corr=read(root/'per_task_correlations.csv');assert len(task_corr)==48
    for saved in task_corr:
        rs=[r for r in pred if r['suite']==saved['suite'] and r['task_id']==saved['task_id'] and (saved['scope']=='all_oof' or r['fold']==saved['scope'])]
        check(saved,{'states':len(rs),'rho_d29_nstar':rho([float(r['score']) for r in rs],[int(r['nstar']) for r in rs]),'rho_nhat_nstar':rho([int(r['nhat']) for r in rs],[int(r['nstar']) for r in rs])})
    for saved in read(root/'correlation_summary.csv'):
        rs=pred if saved['scope']=='all_oof' else [r for r in pred if r['fold']==saved['scope']]
        check(saved,{'states':len(rs),'global_rho_d29_nstar':rho([float(r['score']) for r in rs],[int(r['nstar']) for r in rs]),'global_rho_nhat_nstar':rho([int(r['nhat']) for r in rs],[int(r['nstar']) for r in rs])})
        for key in ('rho_d29_nstar','rho_nhat_nstar'):
            values=[float(r[key]) for r in task_corr if r['scope']==saved['scope'] and r[key]!='']
            check(saved,{'task_macro_'+key:stats.mean(values) if values else None,'defined_tasks_'+key:len(values)})
    full=json.loads((root/'full_reference_mapping.json').read_text());assert full['reference_only_not_heldout'] is True
    tables['full_reference']=independent_table(source,10);assert full['table']==tables['full_reference']
    table_rows=read(root/'threshold_tables.csv');assert len(table_rows)==40
    for saved in table_rows:
        t=tables[saved['mapping']][int(saved['n'])-1];check(saved,t)
    agreement=read(root/'mapping_agreement.csv');grid=sorted({float(r['score']) for r in source});assert len(agreement)==len(grid)
    for saved,score in zip(agreement,grid):
        ns=[predict(score,tables[f'I{i}']) for i in range(3)];spread=max(ns)-min(ns)
        check(saved,{'score':score,'observed_state_count':sum(float(r['score'])==score for r in source),**{f'nhat_I{i}':ns[i] for i in range(3)},
                     'nhat_full_reference':predict(score,tables['full_reference']),'spread':spread,'three_way_exact':int(spread==0)})
    spreads=[int(r['spread']) for r in agreement]
    mapping_summary=json.loads((root/'mapping_agreement_summary.json').read_text())
    expected={'grid_values':len(grid),'states':550,'three_way_exact_rate':spreads.count(0)/len(grid),
              'spread_eq0':spreads.count(0)/len(grid),'spread_le1':sum(v<=1 for v in spreads)/len(grid),
              'spread_ge2':sum(v>=2 for v in spreads)/len(grid),'spread_ge3':sum(v>=3 for v in spreads)/len(grid),
              'spread_mean':stats.mean(spreads),'spread_max':max(spreads)}
    check(mapping_summary,expected)
    pairs=read(root/'mapping_pairwise_metrics.csv');assert len(pairs)==6
    for saved in pairs:
        d=[abs(predict(s,tables[saved['mapping_a']])-predict(s,tables[saved['mapping_b']])) for s in grid]
        check(saved,{'grid_values':len(grid),'mean_absolute_n_difference':stats.mean(d),'max_absolute_n_difference':max(d),'exact_rate':d.count(0)/len(d),'within_one_rate':sum(v<=1 for v in d)/len(d)})
    for saved in read(root/'threshold_stability.csv'):
        ts=[tables[f'I{i}'][int(saved['n'])-1] for i in range(3)];values=[t['theta'] for t in ts if t['status']=='enabled']
        check(saved,{**{f'theta_I{i}':ts[i]['theta'] for i in range(3)},**{f'status_I{i}':ts[i]['status'] for i in range(3)},
                     'enabled_fold_count':len(values),'mean_enabled':stats.mean(values) if values else None,'std_enabled':stats.pstdev(values) if values else None,
                     'range_enabled':max(values)-min(values) if values else None})
    for saved in read(root/'mapping_disagreement_by_episode.csv'):
        rs=[r for r in pred if r['suite']==saved['suite'] and r['task_id']==saved['task_id'] and r['episode_id']==saved['instance_id']]
        d=[max(predict(float(r['score']),tables[f'I{i}']) for i in range(3))-min(predict(float(r['score']),tables[f'I{i}']) for i in range(3)) for r in rs]
        check(saved,{'states':len(d),'spread_ge2_rate':sum(v>=2 for v in d)/len(d),'spread_ge3_rate':sum(v>=3 for v in d)/len(d),'mean_spread':stats.mean(d)})
    summary=json.loads((root/'SUMMARY.json').read_text());check(summary['all_oof'],metrics(pred))
    check(summary['episodes_equal_weighted'],distribution([float(r['nhat_mean']) for r in episodes],'episode_mean_nhat_'))
    check(summary['tasks_equal_weighted'],{'mean_std_rollout_means':stats.mean(float(r['std_rollout_mean_nhat']) for r in task_consistency),
          'mean_range_rollout_means':stats.mean(float(r['range_rollout_mean_nhat']) for r in task_consistency),
          'max_range_rollout_means':max(float(r['range_rollout_mean_nhat']) for r in task_consistency)})
    check(summary['mapping_agreement'],expected)
    for name in ('mapping_curves.png','nhat_distribution_by_fold.png','per_task_instance_mean_nhat.png'):assert (root/name).stat().st_size>1000
    return {'states_verified':550,'episodes_heldout_exactly_once':36,'folds':3,'independently_refit_tables':4,
            'all_saved_summary_metrics_recomputed':True,'prediction_labels_match_source':True,'calibration_episode_isolation':True}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--raw',type=Path,required=True);parser.add_argument('--analysis',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(verify(args.raw,args.analysis),indent=2))
