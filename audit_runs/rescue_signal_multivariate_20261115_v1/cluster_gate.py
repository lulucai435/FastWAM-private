"""Posthoc development follow-up: scene-held-out nearest-cluster gate.

Each held-out scene is excluded before scaling, PCA, centroid fitting and
cluster label scoring. The question arose after inspecting global clusters;
this is explicitly a development-set follow-up, not independent validation.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from classify import load_dataset, train_weights, summarize
from explore import standardize_pca, kmeans


ROOT=Path(__file__).resolve().parent
FAMILIES=('history_phase','history_video','history_world_action')
SEED=20261115


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit_geometry(train,test):
    _,coordinates,info=standardize_pca(train)
    mean=np.asarray(info['mean']);std=np.asarray(info['std'])
    active=std>1e-12
    transformed=(test-mean)/np.where(active,std,1.)
    transformed[:,~active]=0.
    held_coordinates=transformed@np.asarray(info['loadings']).T
    info=dict(info,fitting_scope='Training scenes only; held-out rows never enter mean, std, PCA or kmeans',
              train_rows=len(train),held_out_rows=len(test),pca_coordinate_whitening=False)
    return coordinates,held_coordinates,info


def score_clusters(assignment,y,groups,centers):
    weights=train_weights(y,groups)
    prior=float(np.sum(weights*y))
    scores=[];details=[]
    for cluster in range(len(centers)):
        selected=assignment==cluster
        mass=float(weights[selected].sum())
        positive_mass=float(weights[selected & (y==1)].sum())
        score=positive_mass/mass if mass>0 else prior
        scores.append(score)
        details.append(dict(cluster=cluster,training_states=int(selected.sum()),
                            training_rescues=int(y[selected].sum()),training_weight_mass=mass,
                            positive_weight_mass=positive_mass,score=float(score),
                            fallback='training prior because cluster has no weight' if mass<=0 else None))
    return np.asarray(scores),details,weights


def cross_validate(rows,x,feature_names):
    y=np.array([r['delta_sr']>0 for r in rows],dtype=int)
    groups=np.array([r['group'] for r in rows])
    predicted=np.full(len(rows),np.nan);prediction_records=[None]*len(rows);folds=[]
    for group in np.unique(groups):
        train_idx=np.where(groups!=group)[0];test_idx=np.where(groups==group)[0]
        train_rows=[rows[i] for i in train_idx]
        test_rows=[rows[i] for i in test_idx]
        assert set(groups[train_idx]).isdisjoint(set(groups[test_idx]))
        train,test,pca=fit_geometry(x[train_idx],x[test_idx])
        clusters=kmeans(train,requested_k=3,starts=20,seed=SEED)
        train_labels=clusters['labels'];centers=clusters['centers']
        scores,cluster_info,weights=score_clusters(train_labels,y[train_idx],groups[train_idx],centers)
        squared_distances=((test[:,None,:]-centers[None,:,:])**2).sum(-1)
        assigned=squared_distances.argmin(1)
        for record in cluster_info:
            ci=record['cluster'];indices=np.where(train_labels==ci)[0]
            record['training_members']=[dict(state_id=train_rows[j]['state_id'],group=train_rows[j]['group'],
                delta_sr=train_rows[j]['delta_sr'],weight=float(weights[j])) for j in indices]
            record['training_harms']=sum(train_rows[j]['delta_sr']==-1 for j in indices)
            record['training_ties']=sum(train_rows[j]['delta_sr']==0 for j in indices)
            record['contains_only_training_rescue']=bool(record['training_rescues']==1 and y[train_idx].sum()==1)
        for j,i in enumerate(test_idx):
            ci=int(assigned[j]);predicted[i]=scores[ci]
            prediction_records[i]=dict(**{key:rows[i][key] for key in ('state_id','task','scene','group','index','delta_sr')},
                oof_score=float(scores[ci]),recommend_upgrade=bool(scores[ci]>=.5),
                assigned_training_cluster=ci,distance_to_cluster=float(np.sqrt(squared_distances[j,ci])),
                all_cluster_squared_distances=squared_distances[j].tolist(),
                assigned_cluster_training_states=cluster_info[ci]['training_states'],
                assigned_cluster_training_rescues=cluster_info[ci]['training_rescues'],
                assigned_cluster_contains_only_training_rescue=cluster_info[ci]['contains_only_training_rescue'],
                assigned_cluster_training_state_ids=[v['state_id'] for v in cluster_info[ci]['training_members']])
        folds.append(dict(held_out_scene=str(group),train_state_ids=[r['state_id'] for r in train_rows],
            test_state_ids=[r['state_id'] for r in test_rows],train_states=len(train_rows),test_states=len(test_rows),
            training_rescues=int(y[train_idx].sum()),training_harms=sum(r['delta_sr']==-1 for r in train_rows),
            selected_feature_names=feature_names,pca=pca,
            kmeans={key:(value.tolist() if isinstance(value,np.ndarray) else value) for key,value in clusters.items()},
            training_clusters=cluster_info))
    assert np.isfinite(predicted).all() and all(v is not None for v in prediction_records)
    return dict(summary=summarize(rows,predicted),predictions=prediction_records,folds=folds,
                positive_case_details=[v for v in prediction_records if v['delta_sr']>0])


def self_test():
    rng=np.random.default_rng(123)
    train=rng.normal(size=(12,8));test=rng.normal(size=(3,8))
    a,b,pca=fit_geometry(train,test)
    a2,_,pca2=fit_geometry(train,test*100000)
    assert np.array_equal(a,a2) and pca==pca2
    labels1=kmeans(a,3,20,SEED)['labels']
    labels2=kmeans(a,3,20,SEED)['labels']
    assert np.array_equal(labels1,labels2)
    rows=[];x=[]
    for group in range(4):
        for k,base in enumerate([[-2.,-2.,0.],[0.,2.,0.],[2.,-2.,0.]]):
            rows.append(dict(state_id=f'g{group}_s{k}',task='toy',scene=group,group=f'toy/{group}',
                index=k+1,delta_sr=1 if k==1 else (-1 if k==2 else 0),history_available=True))
            x.append(np.asarray(base)+rng.normal(scale=.01,size=3))
    result=cross_validate(rows,np.array(x),['a','b','c'])
    assert result['summary']['rescue_tp']==4 and result['summary']['harm_fp']==0 and result['summary']['tie_fp']==0
    for fold in result['folds']:
        assert set(fold['train_state_ids']).isdisjoint(fold['test_state_ids'])
        assert all(m['group']!=fold['held_out_scene'] for c in fold['training_clusters'] for m in c['training_members'])
    assert len(result['predictions'])==12
    return dict(status='passed',checks=['held-out values do not affect training scaling/PCA',
        'deterministic fixed-seed kmeans','scene-separated fold membership',
        'known separable prototype classes recover held-out positives without harm/tie errors',
        'each state has one held-out prediction'])


def verify_extension(root):
    manifest=read(root/'CLUSTER_GATE_MANIFEST.json')
    for path,digest in manifest['files'].items():
        if sha(path)!=digest:raise ValueError(('Extension file hash mismatch',path))
    parent=root/'MANIFEST.json'
    if sha(parent)!=manifest['parent_manifest_sha256']:raise ValueError('Parent manifest changed')
    for path,digest in read(parent)['files'].items():
        if sha(path)!=digest:raise ValueError(('Parent frozen input/source changed',path))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:print(json.dumps(self_test(),indent=2));return
    verify_extension(args.root)
    _,families=load_dataset(args.root)
    results=[]
    for name,family,rows,full in families:
        if name not in FAMILIES:continue
        if family['cohort']!='history':raise ValueError('History-only follow-up')
        selected=list(range(full.shape[1])) if name=='history_phase' else [
            i for i in range(full.shape[1]) if i not in family['nuisance_columns']]
        feature_names=[family['feature_names'][i] for i in selected]
        result=cross_validate(rows,full[:,selected],feature_names)
        results.append(dict(family=name,selected_dimensions=len(selected),nuisance_included=name=='history_phase',**result))
    if {r['family'] for r in results}!=set(FAMILIES):raise ValueError('Missing fixed family')
    output=dict(protocol=read(args.root/'CLUSTER_GATE_PROTOCOL.json'),
        extension_manifest_sha256=sha(args.root/'CLUSTER_GATE_MANIFEST.json'),results=results)
    out=args.root/'results';out.mkdir(exist_ok=True)
    (out/'CLUSTER_GATE_RESULTS.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    summary=[dict(family=r['family'],**r['summary']) for r in results]
    (out/'CLUSTER_GATE_SUMMARY.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    flat=[dict(family=r['family'],**{k:v for k,v in row.items() if not isinstance(v,list)}) for r in results for row in r['predictions']]
    with (out/'cluster_gate_oof_predictions.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
