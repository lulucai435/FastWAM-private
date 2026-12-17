"""Fit the two established proxy heads on the original offline cohort."""
import importlib.util
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from common import ROOT, PARENT, cases, protocol, read, sha, write
from phase_features import input_vector, predict

SOURCE = ROOT.parent/'rgb_action_phase_20261125_v1'


def fit(x, y):
    mean = x.mean(0)
    std = x.std(0).clip(.01)
    normalized = (x-mean)/std
    def objective(weights):
        margin = normalized@weights[:-1]+weights[-1]
        err = expit(margin)-y
        penalty = .05*weights[:-1]
        loss = np.mean(np.logaddexp(0,margin)-y*margin)+.5*(penalty@weights[:-1])
        return loss,np.r_[normalized.T@err/len(x)+penalty,err.mean()]
    result = minimize(objective,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B')
    assert result.success,result.message
    raw = result.x
    scores = expit(normalized@raw[:-1]+raw[-1])
    return dict(mean=mean.tolist(),std=std.tolist(),weights=raw[:-1].tolist(),bias=float(raw[-1]),
                threshold=float(np.quantile(scores,1-y.mean())),positives=int(y.sum()))


def main():
    spec = importlib.util.spec_from_file_location('existing_offline_compare',SOURCE/'compare.py')
    offline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(offline)
    cohort = read(SOURCE/'COHORT.json')
    assert offline.cohort()==cohort
    train_seeds = {(r['task'],read(r['file'])['scene_seed']) for r in cohort}
    test_seeds = {(task,read(PARENT/'pairs'/task/f"{row['scene_id']:04d}.json")['scene_seed'])
                  for task in protocol()['tasks'] for row in cases(task)}
    assert len(train_seeds)==12 and len(test_seeds)==22 and not train_seeds & test_seeds
    rows,features,labels,_ = offline.load_features(cohort)
    assert len(rows)==791 and labels.sum(0).tolist()==[80,161]
    models = {}
    for arm,x in zip(('action_budget','rgb_action_budget'), features):
        heads = {}
        for i,name in enumerate(('approach_or_contact','transport_proxy')):
            heads[name] = fit(x,labels[:,i])
            scores = np.array([predict(heads[name], row) for row in x])
            np.testing.assert_allclose(scores,offline.model(x,labels[:,i])(x),rtol=2e-5,atol=2e-6)
        models[arm] = heads
    meta = dict(cohort_sha256=sha(SOURCE/'COHORT.json'),input_rows=len(rows),
                train_scene_seeds=sorted(train_seeds),test_scene_seeds=sorted(test_seeds),models=models)
    write(ROOT/'SELECTORS.json',meta)
    print('SELECTORS_FIT',len(rows),len(train_seeds),len(test_seeds),flush=True)


if __name__=='__main__':
    main()
