"""Meaningful CPU gates: exact ACS objective, budgets, leakage and selection."""
import itertools
import sys
import numpy as np
from common import ROOT,BASE,BUDGETS,read,dump
sys.path.append(str(BASE))
from prepare import solve
from protocol import optimal_updates,schedule_score,fixed_mask
from budget_selectors import isotonic_fit,isotonic_predict,fit_routes,predict,choose


def main():
    rng=np.random.default_rng(481)
    sim=rng.normal(size=(30,10,10))
    for b in BUDGETS:
        mask,repairs=solve(sim,b)
        assert not mask[0].any() and not mask[1,:3].any() and not mask.all(1).any()
        if b:
            assert np.array_equal(mask.sum(0),fixed_mask(b).sum(0))
    # Verify DP against exhaustive enumeration, including forced probe prefix.
    for count in (2,3,5,8):
        steps,score=optimal_updates(sim[0],count)
        brute=max(schedule_score(sim[0],[0,*tail]) for tail in itertools.combinations(range(1,10),count-1))
        assert abs(score-brute)<1e-10
        tail,score=optimal_updates(sim[0,1:,1:],count-1)
        actual=schedule_score(sim[0],[0,*[v+1 for v in tail]])
        brute=max(schedule_score(sim[0],[0,1,*rest]) for rest in itertools.combinations(range(2,10),count-2))
        assert abs(actual-brute)<1e-10
    f=isotonic_fit(np.array([0,1,1,2,3]),np.array([3.,2,4,1,8]))
    assert np.all(np.diff(f['y'])>=0)
    assert np.isfinite(isotonic_predict(f,[-100,100])).all()
    features=[dict(probe_score=float(v),obs_score=float(v*v),world_score=float(v+1),
        obs_history_available=1.) for v in np.linspace(.01,1,40)]
    errors=np.column_stack([np.zeros(40),np.linspace(.001,.01,40),
        np.linspace(.002,.02,40),np.linspace(.004,.04,40)])
    train=np.arange(20);val=np.arange(20,30);test=np.arange(30,40)
    fitted=fit_routes(features,errors,train,val,[.1,1,10])
    changed=errors.copy();changed[test,1:]=999
    assert fitted==fit_routes(features,changed,train,val,[.1,1,10]),'Test label leakage'
    for model in fitted.values():
        p=predict(model,features,test)
        assert p.shape==(10,4) and np.isfinite(p).all() and not p[:,0].any()
    p=np.array([[0,.02,.001,.03],[0,.1,.2,.3]])
    assert choose(p,[60,50,40,30],.005).tolist()==[2,0]
    # Non-monotonic actual error does not justify forcing monotonic budget risk.
    dump(ROOT/'LOCAL_VALIDATION.json',dict(passed=True,checks=[
        'DP agrees with exhaustive interval optimization',
        'Probe prefix and per-layer budgets preserved at every budget',
        'No completely skipped denoise step',
        'Isotonic ties and extrapolation',
        'Fitted models invariant to changing test labels',
        'Routing uses predicted risk, accepts nonmonotonic risk, and falls back to Full']))
    print('LOCAL_VALIDATION_PASSED')


if __name__=='__main__':main()
