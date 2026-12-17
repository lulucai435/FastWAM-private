"""Export the fixed full32-development cluster model and audit CPU parity.

This script is CPU-only. Never import it in a worker that needs CUDA: the
historical analysis imports deliberately disable GPU visibility.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import importlib.util
import json
import hashlib
import sys
from pathlib import Path
import numpy as np

from gate_model import GateModel, build_history_features, feature_names

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'rescue_signal_multivariate_20261115_v1'
VIDEO=ROOT.parent/'rescue_signal_video_qkv_20261114_v1'
ACTION=ROOT.parent/'rescue_signal_video_action_20261114_v1'


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec)
    sys.modules[name]=value
    spec.loader.exec_module(value)
    return value


def main():
    # Verify both original multivariate files and the follow-up rule before fit.
    pins={}
    for filename in ('MANIFEST.json','CLUSTER_GATE_MANIFEST.json'):
        p=SOURCE/filename;pins[str(p)]=sha(p)
        for path,digest in read(p)['files'].items():
            if sha(path)!=digest:raise ValueError(('Frozen source changed',path))
            pins[str(path)]=digest
    explore=module('_cluster_export_explore',SOURCE/'explore.py')
    classify=module('_cluster_export_classify',SOURCE/'classify.py')
    data=read(SOURCE/'DATASET.json')
    family=data['families']['history_world_action']
    selected=[i for i in range(len(family['feature_names'])) if i not in family['nuisance_columns']]
    names=[family['feature_names'][i] for i in selected]
    assert names==feature_names() and len(names)==681
    indices=[i for i,row in enumerate(data['rows']) if row['history_available']]
    rows=[data['rows'][i] for i in indices]
    assert len(rows)==32
    with np.load(SOURCE/'DATASET.npz',allow_pickle=False) as z:
        x=np.asarray(z[family['array_key']][indices][:,selected],dtype=np.float64)
    assert x.shape==(32,681) and np.isfinite(x).all()
    checks=[]
    for i,row in enumerate(rows):
        arrays=[]
        for source in (VIDEO,ACTION):
            p=source/'features'/row['state_id']/'FEATURES.npz'
            receipt=read(p.with_name('COMPLETE.json'))
            if sha(p)!=receipt['features_sha256']:raise ValueError(('Feature checksum',p))
            pins[str(p)]=sha(p);pins[str(p.with_name('COMPLETE.json'))]=sha(p.with_name('COMPLETE.json'))
            with np.load(p,allow_pickle=False) as z:arrays.append({k:z[k].copy() for k in z.files})
        vector=build_history_features(*arrays)
        max_abs=float(np.abs(vector-x[i]).max())
        exact=bool(np.array_equal(vector,x[i]))
        if not exact:raise AssertionError(('Live shared feature arithmetic differs',row['state_id'],max_abs))
        checks.append(dict(state_id=row['state_id'],feature_exact=True,max_abs=max_abs))
    _,coordinates,pca=explore.standardize_pca(x)
    clustered=explore.kmeans(coordinates,requested_k=3,starts=20,seed=20261115)
    assignment=clustered['labels'];centers=clustered['centers']
    y=np.asarray([int(row['delta_sr']>0) for row in rows]);groups=np.asarray([row['group'] for row in rows])
    weights=classify.train_weights(y,groups)
    scores=[];members=[]
    for ci in range(3):
        mask=assignment==ci
        score=float(np.sum(weights[mask]*y[mask])/weights[mask].sum())
        scores.append(score)
        members.append(dict(cluster=ci,score=score,budget=165 if score>=.5 else 97,
                            members=[dict(**rows[j],training_weight=float(weights[j])) for j in np.where(mask)[0]]))
    np.savez_compressed(ROOT/'TRAINED_GATE.npz',mean=np.asarray(pca['mean']),std=np.asarray(pca['std']),
                        loadings=np.asarray(pca['loadings']),centers=centers,cluster_scores=np.asarray(scores))
    info=dict(schema='full32_history_world_action_cluster_gate_v1',
        artifact_sha256=sha(ROOT/'TRAINED_GATE.npz'),input_dimensions=681,feature_names=names,
        threshold=.5,threshold_operator='>=',budgets=dict(low=97,high=165),
        missing_history='Caller uses its explicitly configured cold-start budget before feature extraction; missing history never zero filled',
        training_states=32,training_groups=sorted(set(groups)),training_rescues=int(y.sum()),
        training_high_states=int(sum(scores[ci]>=.5 for ci in assignment)),
        training_high_fraction=float(np.mean([scores[ci]>=.5 for ci in assignment])),
        training_data_is_development=True,hyperparameter_search=False,
        pca=pca,clustering=dict(k=3,starts=20,seed=20261115,chosen_start=clustered['chosen_start'],
                               inertia=clustered['inertia'],iterations=clustered['iterations']),
        training_cluster_members=members,source_files=pins,
        calibration='Class/scene reweighted cluster score, not a calibrated rescue probability',
        protocol='Full32 fit using exactly the fixed source cluster_gate algorithm; no adjustment from new validation scenes')
    write(ROOT/'TRAINED_GATE.json',info)
    model=GateModel(ROOT/'TRAINED_GATE.npz')
    max_coordinate_error=0.;minimum_margin=float('inf')
    predictions=[]
    for i,row in enumerate(rows):
        prediction=model.predict(x[i])
        # Exported matrix multiplication can differ from U*S at round-off.
        error=float(np.max(np.abs(np.asarray(prediction['coordinate'])-coordinates[i])))
        if error>1e-10:raise AssertionError(('PCA export mismatch',row['state_id'],error))
        if prediction['cluster']!=int(assignment[i]):raise AssertionError('Cluster export mismatch')
        if prediction['score']!=scores[assignment[i]]:raise AssertionError('Score export mismatch')
        max_coordinate_error=max(max_coordinate_error,error)
        sorted_distances=sorted(prediction['squared_distances'])
        minimum_margin=min(minimum_margin,sorted_distances[1]-sorted_distances[0])
        predictions.append(dict(state_id=row['state_id'],**prediction))
    check=dict(status='passed',feature_parity_states=32,feature_exact_states=32,
               maximum_feature_abs_error=max(c['max_abs'] for c in checks),
               export_assignment_score_budget_exact_states=32,maximum_pca_coordinate_abs_error=max_coordinate_error,
               minimum_training_squared_distance_margin=minimum_margin,
               gpu_used=False,states=checks,training_predictions=predictions,
               gate_artifact_sha256=sha(ROOT/'TRAINED_GATE.npz'),gate_metadata_sha256=sha(ROOT/'TRAINED_GATE.json'))
    write(ROOT/'GATE_EXPORT_CHECKS.json',check)
    print(json.dumps(dict(status='passed',states=32,dimensions=681,feature_exact=32,
                         cluster_scores=scores,cluster_counts=np.bincount(assignment).tolist(),
                         maximum_pca_coordinate_error=max_coordinate_error),indent=2))


if __name__=='__main__':main()
