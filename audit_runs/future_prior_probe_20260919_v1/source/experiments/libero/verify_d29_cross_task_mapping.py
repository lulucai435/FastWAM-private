"""Independent CPU/read-only verifier of exact existing maps and saved metrics."""
import argparse
import csv
import hashlib
import json
import math
import statistics as stats
from pathlib import Path

GROUPS={'4cal':['4cal_A','4cal_B','4cal_C'],'8cal':['8cal_hold0','8cal_hold1','8cal_hold2']}


def read(path):
    with path.open(newline='') as stream:return list(csv.DictReader(stream))


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def check(saved,expected):
    for key,value in expected.items():
        if value is None:assert saved[key] in ('',None),(key,saved[key])
        elif isinstance(value,(int,float)):
            assert math.isclose(float(saved[key]),value,abs_tol=1e-12,rel_tol=1e-12),(key,saved[key],value)
        else:assert saved[key]==value,(key,saved[key],value)


def predict(score,table):
    candidates=[r['n'] for r in table if r['status']=='fallback' or (r['status']=='enabled' and score<=r['theta'])]
    return min(candidates)


def spread_metrics(spread):
    count=len(spread)
    return {'grid_values':count,'exact_agreement':spread.count(0)/count,'within_one':sum(v<=1 for v in spread)/count,
            'spread_ge2':sum(v>=2 for v in spread)/count,'spread_ge3':sum(v>=3 for v in spread)/count,
            'mean_spread':stats.mean(spread),'median_spread':stats.median(spread),'max_spread':max(spread),
            **{f'spread_count_{i}':spread.count(i) for i in range(10)}}


def quantile(values,q):
    a=sorted(values);pos=(len(a)-1)*q;lo=math.floor(pos);hi=math.ceil(pos)
    return a[lo] if lo==hi else a[lo]*(hi-pos)+a[hi]*(pos-lo)


def rank(values):
    return [1+sum(v<x for v in values)+(sum(v==x for v in values)-1)/2 for x in values]


def rho(a,b):
    return stats.correlation(rank(a),rank(b))


def verify(source_root,root):
    source=read(source_root/'raw/states.csv');source.sort(key=lambda r:float(r['score']))
    assert len(source)==len({r['state_id'] for r in source})==len({float(r['score']) for r in source})==550
    provenance=json.loads((root/'PROVENANCE.json').read_text())
    unchanged=json.loads((root/'INPUTS_UNCHANGED.json').read_text())
    assert unchanged['matches_before'] is True and unchanged['input_hashes_after']==provenance['input_hashes_before']
    for path,value in provenance['input_hashes_before'].items():assert sha(Path(path))==value
    for path,value in provenance['source_hashes'].items():assert sha(Path(path))==value
    for key in ('loaded_maps_not_refit','threshold_builder_unchanged','no_model_inference','no_gpu_job','no_oracle_sweep','no_rollout'):assert provenance[key] is True
    assert provenance['primary_labels_used'] is False
    marker=json.loads((root/'PRIMARY_COMPLETE.json').read_text())
    assert marker['label_free_primary_complete_before_secondary'] is True and marker['thresholds_fitted_or_tuned'] is False
    assert marker['common_population_state_ids']==[r['state_id'] for r in source]
    for name,value in marker['primary_file_hashes'].items():assert sha(root/name)==value
    copies=json.loads((root/'frozen_mapping_copies.json').read_text());assert len(copies)==6
    mapped={};summary=read(root/'summary_metrics.csv');assert len(summary)==6
    for group,names in GROUPS.items():
        for name in names:
            original=json.loads((source_root/'analysis'/f'{name}_lookup_90_frozen.json').read_text())
            assert copies[name]==original
            payload=dict(original);digest=payload.pop('sha256')
            assert hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()==digest
            assert original['coverage']==.9 and original['minimum_accepted']==10
            table=original['table'];assert [r['n'] for r in table]==list(range(1,11))
            assert table[-1]['status']=='fallback' and table[-1]['theta']=='+inf'
            assert [r['theta'] if r['status']=='enabled' else -math.inf for r in table[:-1]]==sorted(r['theta'] if r['status']=='enabled' else -math.inf for r in table[:-1])
            # Boundary probes independently check inclusive acceptance, ties and fallback.
            for threshold in table[:-1]:
                if threshold['status']=='disabled':assert threshold['theta'] is None
                else:
                    theta=threshold['theta'];assert predict(theta,table)<=threshold['n']
            assert predict(1e100,table)==10
            mapped[name]=[predict(float(r['score']),table) for r in source]
            saved=next(r for r in summary if r['mapping']==name);n=mapped[name]
            check(saved,{'grid_values':550,'mean_nhat':stats.mean(n),'median_nhat':stats.median(n),'p25_nhat':quantile(n,.25),'p75_nhat':quantile(n,.75),
                         'min_nhat':min(n),'max_nhat':max(n),'theoretical_nfe_reduction':1-stats.mean(n)/10,**{f'nhat_count_{i}':n.count(i) for i in range(1,11)}})
        common=read(root/f'common_grid_predictions_{group}.csv');assert len(common)==550
        spreads=[]
        for index,(saved,original) in enumerate(zip(common,source)):
            for key in ('state_id','suite','task_id','episode_id','chunk','score'):assert saved[key]==original[key]
            assert 'nstar' not in saved
            ns=[mapped[name][index] for name in names];s=max(ns)-min(ns);spreads.append(s)
            check(saved,{**{f'nhat_{name}':ns[i] for i,name in enumerate(names)},'spread':s})
        agreement=read(root/f'mapping_agreement_{group}.csv');assert len(agreement)==1
        check(agreement[0],spread_metrics(spreads))
        pairs=read(root/f'mapping_pairwise_{group}.csv');assert len(pairs)==3
        assert {(r['mapping_a'],r['mapping_b']) for r in pairs}=={(names[0],names[1]),(names[0],names[2]),(names[1],names[2])}
        for saved in pairs:
            d=[abs(a-b) for a,b in zip(mapped[saved['mapping_a']],mapped[saved['mapping_b']])]
            check(saved,{'grid_values':550,'mean_absolute_difference':stats.mean(d),'median_absolute_difference':stats.median(d),
                         'exact_agreement':d.count(0)/550,'within_one':sum(v<=1 for v in d)/550,'within_two':sum(v<=2 for v in d)/550,'max_absolute_difference':max(d)})
        stability=read(root/f'threshold_stability_{group}.csv');assert [int(r['n']) for r in stability]==list(range(1,10))
        for saved in stability:
            ts=[copies[name]['table'][int(saved['n'])-1] for name in names];values=[t['theta'] for t in ts if t['status']=='enabled']
            check(saved,{**{f'theta_{name}':ts[i]['theta'] for i,name in enumerate(names)},**{f'status_{name}':ts[i]['status'] for i,name in enumerate(names)},
                         'enabled_count':len(values),'mean_enabled':stats.mean(values) if values else None,'std_enabled':stats.pstdev(values) if values else None,
                         'range_enabled':max(values)-min(values) if values else None})
        tasks=read(root/f'per_task_disagreement_{group}.csv');assert len(tasks)==12
        assert {(r['suite'],r['task_id']) for r in tasks}=={(r['suite'],r['task_id']) for r in source}
        for saved in tasks:
            values=[s for row,s in zip(source,spreads) if row['suite']==saved['suite'] and row['task_id']==saved['task_id']]
            check(saved,spread_metrics(values))
    labels=[int(r['nstar']) for r in source]
    sanity=read(root/'secondary_nstar_correlations.csv');assert len(sanity)==7
    for saved in sanity:
        values=[float(r['score']) for r in source] if saved['mapping']=='d29' else mapped[saved['mapping']]
        check(saved,{'states':550,'rho_with_nstar':rho(values,labels),'reference_population':'all550_descriptive_not_heldout'})
    for name in ('mapping_curves_4cal.png','mapping_curves_8cal.png','mapping_spread_by_d29.png'):assert (root/name).stat().st_size>1000
    return {'original_maps_loaded_exactly':6,'identical_common_grid_values':550,'independently_recomputed_groups':2,
            'independently_recomputed_pairs':6,'per_task_localization_checked':24,'all_summary_metrics_recomputed':True,
            'original_input_hashes_unchanged':True,'thresholds_not_refit':True,'primary_label_free':True}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-root',type=Path,required=True);parser.add_argument('--analysis',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(verify(args.source_root,args.analysis),indent=2))
