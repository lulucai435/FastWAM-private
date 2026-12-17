"""Cross-check the independent collector using known and adversarial inputs."""
import copy

import numpy as np
import pytest

import analysis
import recheck


def test_manual_ranks_and_pairwise_classification():
    np.testing.assert_array_equal(recheck.ranks([3,1,1,2]),[4,1.5,1.5,3])
    assert recheck.correlation([1,2,3],[3,2,1])==-1
    assert recheck.correlation([1,1,1],[1,2,3]) is None
    assert recheck.classification([1,1,1,1],[True,False,True,False])==(.5,.5)
    assert recheck.classification([1,2],[True,True])==(None,None)


def test_independent_distance_all_layers_and_kinds():
    rng=np.random.default_rng(91)
    a=rng.normal(size=(30,2,7,17));b=rng.normal(size=a.shape)
    np.testing.assert_allclose(recheck.distance(a,b),analysis.distances(a,b),atol=1e-12,rtol=1e-12)
    with pytest.raises(ValueError):recheck.distance(np.zeros_like(a),b)


@pytest.fixture(scope='module')
def audit():
    rng=np.random.default_rng(184)
    states=[];transitions=[]
    for task in range(2):
        start=len(states)
        for i in range(7):
            states.append(dict(id=len(states),key=['suite',task,0,i],env_step=16*i,
                has_previous=i>0,has_next=i<6))
            if i:
                error=[.01,.03,.04,.11,.15,.3][i-1]
                transitions.append(dict(key=states[-1]['key'],previous_state=start+i-1,current_state=start+i,
                    k4_rmse=error,full16_rmse=error*1.25,reliable=error<.1))
    catalog=dict(states=states,transitions=transitions,seeds=[71,72,73,74])
    scores=rng.uniform(.01,3,size=(12,4,30,2,3))
    return catalog,scores,analysis.summarize(catalog,scores)


def test_independently_recompute_every_table_and_stability(audit):
    catalog,scores,summary=audit
    recheck.check_statistics(summary,scores,catalog)


@pytest.mark.parametrize('corruption',[
    'rho','auroc','ap','full16','demeaned','per_task','sign','score_sd','seed_pair',
    'halves','leave_one_out','seed_range','winner','census','duplicate'])
def test_independent_verifier_detects_corruption(audit,corruption):
    catalog,scores,base=audit;summary=copy.deepcopy(base)
    if corruption in ('rho','auroc','ap','full16','demeaned'):
        field=dict(rho='rho_k4',auroc='reliable_auroc',ap='stale_ap',full16='rho_full16',demeaned='task_demeaned_rho_k4')[corruption]
        summary['table'][0][field]+=.01
    elif corruption=='per_task':summary['per_task'][0]['reliable_auroc']+=.01
    elif corruption=='sign':summary['table'][0]['tasks_positive']+=1
    elif corruption=='score_sd':summary['stability'][0]['score_std_mean']+=.01
    elif corruption=='seed_pair':summary['stability'][0]['pairwise_seed_rho'][0]['rho']+=.01
    elif corruption=='halves':summary['stability'][0]['disjoint_pair_mean_rho'][0]['second']=[71,72]
    elif corruption=='leave_one_out':summary['stability'][0]['seed_vs_other_three_rho'][0]['rho']+=.01
    elif corruption=='seed_range':summary['stability'][0]['rho_k4_seed_range'][0]-=.01
    elif corruption=='winner':summary['best']=None
    elif corruption=='census':summary['stale']+=1
    else:summary['table'][1]=copy.deepcopy(summary['table'][0])
    with pytest.raises(AssertionError):recheck.check_statistics(summary,scores,catalog)
