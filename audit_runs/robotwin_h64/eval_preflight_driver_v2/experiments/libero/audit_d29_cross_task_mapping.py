"""CPU-only comparison of six existing frozen maps; never fits thresholds."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from calibrate_token_dispersion import SUITES, allocate, write_csv

GROUPS={'4cal':['4cal_A','4cal_B','4cal_C'],'8cal':['8cal_hold0','8cal_hold1','8cal_hold2']}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path,value):
    path.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n')


def csv_rows(path):
    with path.open(newline='') as stream:return list(csv.DictReader(stream))


def score_only_rows(path):
    """Discard historical labels; primary analysis only sees identity and score."""
    return [{k:r[k] for k in ('state_id','suite','task_id','episode_id','chunk','score')} for r in csv_rows(path)]


def load_map(path,name):
    payload=json.loads(path.read_text());content={k:v for k,v in payload.items() if k!='sha256'}
    assert hashlib.sha256(json.dumps(content,sort_keys=True,allow_nan=False).encode()).hexdigest()==payload['sha256']
    assert payload['coverage']==.9 and payload['minimum_accepted']==10 and payload['split']==name
    ids={ord(name[-1])-ord('A')} if name.startswith('4cal') else set(range(3))-{int(name[-1])}
    assert set(map(tuple,payload['calibration_tasks']))=={(s,t) for s in SUITES for t in ids}
    table=payload['table'];assert [t['n'] for t in table]==list(range(1,11))
    previous=-np.inf
    for t in table[:-1]:
        assert t['status'] in ('enabled','disabled')
        theta=t['theta'] if t['status']=='enabled' else -np.inf
        assert theta>=previous;previous=theta
        assert (t['theta'] is None)==(t['status']=='disabled')
    assert table[-1]['theta']=='+inf' and table[-1]['status']=='fallback'
    return payload


def spread_metrics(values):
    values=np.asarray(values,int)
    return {'grid_values':len(values),'exact_agreement':float(np.mean(values==0)),'within_one':float(np.mean(values<=1)),
            'spread_ge2':float(np.mean(values>=2)),'spread_ge3':float(np.mean(values>=3)),
            'mean_spread':float(np.mean(values)),'median_spread':float(np.median(values)),'max_spread':int(values.max()),
            **{f'spread_count_{i}':int(np.sum(values==i)) for i in range(10)}}


def compute_metrics(values):
    values=np.asarray(values,int)
    return {'grid_values':len(values),'mean_nhat':float(values.mean()),'median_nhat':float(np.median(values)),
            'p25_nhat':float(np.percentile(values,25)),'p75_nhat':float(np.percentile(values,75)),
            'min_nhat':int(values.min()),'max_nhat':int(values.max()),'theoretical_nfe_reduction':float(1-values.mean()/10),
            **{f'nhat_count_{i}':int(np.sum(values==i)) for i in range(1,11)}}


def primary(rows,payloads,output):
    scores=[float(r['score']) for r in rows]
    compute=[];predictions={};spreads={}
    for group,names in GROUPS.items():
        mapped={name:allocate(scores,payloads[name]['table']) for name in names}
        predictions.update(mapped)
        spread=np.max(list(mapped.values()),axis=0)-np.min(list(mapped.values()),axis=0);spreads[group]=spread
        common=[r|{f'nhat_{name}':int(mapped[name][i]) for name in names}|{'spread':int(spread[i])} for i,r in enumerate(rows)]
        write_csv(output/f'common_grid_predictions_{group}.csv',common)
        write_csv(output/f'mapping_agreement_{group}.csv',[{'group':group,**spread_metrics(spread)}])
        pairwise=[]
        for a,b in [(names[0],names[1]),(names[0],names[2]),(names[1],names[2])]:
            d=np.abs(mapped[a]-mapped[b])
            pairwise.append({'mapping_a':a,'mapping_b':b,'grid_values':len(d),'mean_absolute_difference':float(d.mean()),
                             'median_absolute_difference':float(np.median(d)),'exact_agreement':float(np.mean(d==0)),
                             'within_one':float(np.mean(d<=1)),'within_two':float(np.mean(d<=2)),'max_absolute_difference':int(d.max())})
        write_csv(output/f'mapping_pairwise_{group}.csv',pairwise)
        stability=[]
        for n in range(1,10):
            ts=[payloads[name]['table'][n-1] for name in names];finite=[t['theta'] for t in ts if t['status']=='enabled']
            stability.append({'n':n,**{f'theta_{name}':ts[i]['theta'] for i,name in enumerate(names)},
                              **{f'status_{name}':ts[i]['status'] for i,name in enumerate(names)},
                              'enabled_count':len(finite),'mean_enabled':float(np.mean(finite)) if finite else None,
                              'std_enabled':float(np.std(finite,ddof=0)) if finite else None,'range_enabled':float(np.ptp(finite)) if finite else None})
        write_csv(output/f'threshold_stability_{group}.csv',stability)
        per_task=[]
        for suite in SUITES:
            for task in range(3):
                mask=np.asarray([r['suite']==suite and int(r['task_id'])==task for r in rows])
                per_task.append({'suite':suite,'task_id':task,**spread_metrics(spread[mask])})
        write_csv(output/f'per_task_disagreement_{group}.csv',per_task)
        compute.extend({'group':group,'mapping':name,**compute_metrics(mapped[name])} for name in names)
    write_csv(output/'summary_metrics.csv',compute)
    plot(output,rows,payloads,spreads)
    save_json(output/'PRIMARY_COMPLETE.json',{'label_free_primary_complete_before_secondary':True,
              'common_population_state_ids':[r['state_id'] for r in rows], 'grid_values':len(rows),
              'primary_file_hashes':{p.name:sha(p) for p in sorted(output.glob('*.csv'))},'thresholds_fitted_or_tuned':False})
    return predictions


def plot(output,rows,payloads,spreads):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    scores=[float(r['score']) for r in rows]
    for group,names in GROUPS.items():
        transitions=[t['theta'] for name in names for t in payloads[name]['table'][:-1] if t['status']=='enabled']
        x=np.unique([min(scores),max(scores)]+transitions+[np.nextafter(t,np.inf) for t in transitions])
        fig,ax=plt.subplots(figsize=(9,5))
        for name in names:ax.step(x,allocate(x,payloads[name]['table']),where='post',label=name)
        ax.set(xlabel='token_dispersion_l29',ylabel='Predicted proper Nhat',yticks=range(1,11),title=f'{group}: existing frozen task-subset mappings')
        ax.legend();fig.tight_layout();fig.savefig(output/f'mapping_curves_{group}.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True)
    for ax,(group,values) in zip(axes,spreads.items()):
        ax.scatter(scores,values,s=14,alpha=.6);ax.set(ylabel=f'{group} spread',yticks=range(0,int(values.max())+1))
    axes[-1].set_xlabel('token_dispersion_l29');fig.tight_layout();fig.savefig(output/'mapping_spread_by_d29.png',dpi=170);plt.close(fig)


def run(source_root,output,commit):
    source_root=source_root.resolve();output=output.resolve()
    assert source_root!=output and source_root not in output.parents,'Original artifacts must remain read-only'
    if output.exists() and any(output.iterdir()):raise FileExistsError(f'Refusing to overwrite {output}')
    output.mkdir(parents=True,exist_ok=True)
    raw=source_root/'raw';rows=score_only_rows(raw/'states.csv');rows.sort(key=lambda r:float(r['score']))
    assert len(rows)==len({r['state_id'] for r in rows})==len({float(r['score']) for r in rows})==550
    assert all(np.isfinite(float(r['score'])) for r in rows)
    assert {(r['suite'],int(r['task_id']),int(r['episode_id'])) for r in rows}=={(s,t,e) for s in SUITES for t in range(3) for e in range(3)}
    paths={name:source_root/'analysis'/f'{name}_lookup_90_frozen.json' for names in GROUPS.values() for name in names}
    inputs=[raw/'states.csv',raw/'primary_inventory.json',raw/'RAW_COMPLETE.json',source_root/'SOURCE_MANIFEST.json',*paths.values()]
    hashes={str(path):sha(path) for path in inputs}
    payloads={name:load_map(path,name) for name,path in paths.items()}
    source=Path(__file__).resolve();builder=source.with_name('calibrate_token_dispersion.py')
    previous_builder=source.parents[2]/'audit_runs/token_dispersion_calibration_20260915_v1/source/experiments/libero/calibrate_token_dispersion.py'
    assert sha(builder)==sha(previous_builder)
    save_json(output/'frozen_mapping_copies.json',payloads)
    save_json(output/'PROVENANCE.json',{'base_commit':commit,'command':sys.argv,'input_root':str(source_root),
              'input_hashes_before':hashes,'source_hashes':{str(p):sha(p) for p in (source,builder,source.with_name('verify_d29_cross_task_mapping.py'))},
              'mapping_paths':{name:str(path) for name,path in paths.items()},'original_source_manifest':json.loads((source_root/'SOURCE_MANIFEST.json').read_text()),
              'threshold_builder_unchanged':True,'loaded_maps_not_refit':True,'no_model_inference':True,'no_gpu_job':True,
              'no_oracle_sweep':True,'no_rollout':True,'primary_labels_used':False,'population_std_ddof':0,
              'common_grid':'all 550 observed unique d29 values; identical population for every mapping','quantile_method':'linear'})
    mapped=primary(rows,payloads,output)
    # Primary artifacts complete. Only now join historical labels for sanity checks.
    labeled={r['state_id']:int(r['nstar']) for r in csv_rows(raw/'states.csv')}
    labels=[labeled[r['state_id']] for r in rows]
    sanity=[{'mapping':'d29','states':550,'rho_with_nstar':float(spearmanr([float(r['score']) for r in rows],labels).statistic),
             'reference_population':'all550_descriptive_not_heldout'}]
    sanity.extend({'mapping':name,'states':550,'rho_with_nstar':float(spearmanr(values,labels).statistic),
                   'reference_population':'all550_descriptive_not_heldout'} for name,values in mapped.items())
    write_csv(output/'secondary_nstar_correlations.csv',sanity)
    assert all(sha(Path(path))==digest for path,digest in hashes.items()),'Original input changed'
    save_json(output/'INPUTS_UNCHANGED.json',{'input_hashes_after':{path:sha(Path(path)) for path in hashes},'matches_before':True})
    print(json.dumps({'output':str(output),'agreement':{g:spread_metrics(np.array([int(r['spread']) for r in csv_rows(output/f'common_grid_predictions_{g}.csv')])) for g in GROUPS},
                      'compute':csv_rows(output/'summary_metrics.csv')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--source-commit',required=True)
    args=parser.parse_args();run(args.source_root,args.output,args.source_commit)
