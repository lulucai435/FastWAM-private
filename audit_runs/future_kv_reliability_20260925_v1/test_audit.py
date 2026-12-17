import copy
import itertools

import numpy as np
import pytest
import torch

from analysis import classification,demean,describe,distances,rho,stability,summarize,validate_inputs
from extract import archive,verify_trace
from prepare import load_tail_errors


def test_exact_existing_tail_definition():
    a=np.zeros((32,7),dtype=np.float32);b=a.copy()
    a[16:20]=.125;a[20:]=.25
    k4,full=load_tail_errors()(a,b,16)
    assert k4==.125
    assert full==pytest.approx(np.sqrt((4*.125**2+12*.25**2)/16))
    assert describe([1,2,3],[.099,.1,.101],[.1,.2,.3],['a']*3)['reliable']==1


def test_distances_are_euclidean_separate_k_v_and_target_relative():
    a=np.array([[[[3.,4.]],[[0.,2.]]]])
    b=np.array([[[[0.,4.]],[[2.,0.]]]])
    d=distances(a,b)
    np.testing.assert_allclose(d[0,0],[3,.75,.2])
    np.testing.assert_allclose(d[0,1],[np.sqrt(8),np.sqrt(2),1])
    np.testing.assert_allclose(distances(a,a),0,atol=1e-15)


@pytest.mark.parametrize('bad',[np.zeros((1,2,1,2)),np.full((1,2,1,2),np.nan),np.ones((1,2))])
def test_invalid_distances_fail(bad):
    with pytest.raises(ValueError):distances(bad,np.ones((1,2,1,2)))


@pytest.mark.parametrize('scores,labels',[
    ([1,1,2,2],[1,0,1,0]),([3,2,1],[1,1,0]),([0,2,1,2,3],[1,0,1,1,0])])
def test_tied_ranking_matches_independent_definition(scores,labels):
    x=np.array(scores);y=np.array(labels,dtype=bool)
    got=classification(x,y)
    pair=[(a>b)+.5*(a==b) for a in x[y] for b in x[~y]]
    ap=sum(np.sum((x==t)&y)/y.sum()*y[x>=t].mean() for t in np.unique(x))
    assert got['auroc']==pytest.approx(np.mean(pair))
    assert got['ap']==pytest.approx(ap)


def test_undefined_metrics_are_not_zero():
    assert rho([1,1,1],[2,3,4]) is None
    assert classification([1,2,3],[1,1,1])==dict(auroc=None,ap=None,reason='single_class')


def test_task_demeaning_removes_between_task_confounding():
    tasks=np.array(['a']*3+['b']*3)
    x=np.array([1,2,3,11,12,13]);y=np.array([3,2,1,13,12,11])
    assert rho(x,y)>0
    assert rho(demean(x,tasks),demean(y,tasks))==pytest.approx(-1)


def test_stability_disjoint_halves_and_leave_one_out():
    x=np.arange(40,dtype=float).reshape(10,4)
    s=stability(x)
    assert len(s['pairwise_seed_rho'])==6 and len(s['disjoint_pair_mean_rho'])==3
    for pair in s['disjoint_pair_mean_rho']:
        assert not set(pair['first'])&set(pair['second'])
        assert pair['rho']==pytest.approx(1)
    assert len(s['seed_vs_other_three_rho'])==4
    assert s['score_std_mean']==pytest.approx(np.std(x[0],ddof=1))


@pytest.fixture
def sample():
    states=[];tr=[]
    for task in range(2):
        base=len(states)
        for i in range(5):
            states.append(dict(key=['suite',task,0,i],env_step=30+i*16,has_previous=i>0,has_next=i<4))
            if i:
                error=[.01,.05,.12,.3][i-1]
                tr.append(dict(key=states[-1]['key'],previous_state=base+i-1,current_state=base+i,
                               k4_rmse=error,full16_rmse=error*2,reliable=error<.1))
    catalog=dict(states=states,transitions=tr,seeds=[71,72,73,74])
    scores=np.ones((8,4,30,2,3))*np.array([t['k4_rmse'] for t in tr])[:,None,None,None,None]
    return catalog,scores


@pytest.mark.parametrize('error',['cross_episode','missing','duplicate','interval','threshold','seed','shape','nan'])
def test_census_rejects_invalid_pairing(sample,error):
    c,s=sample
    if error=='cross_episode':c['states'][1]['key'][2]=9
    elif error=='missing':c['transitions'].pop();s=s[:-1]
    elif error=='duplicate':c['transitions'][1]=copy.deepcopy(c['transitions'][0])
    elif error=='interval':c['states'][1]['env_step']+=1
    elif error=='threshold':c['transitions'][0]['reliable']=False
    elif error=='seed':c['seeds'].reverse()
    elif error=='shape':s=s[:,:3]
    else:s[0,0,0,0,0]=np.nan
    with pytest.raises(ValueError):validate_inputs(c,s)


def test_complete_all_candidates_seeds_and_tasks(sample):
    c,s=sample;r=summarize(c,s)
    assert len(r['table'])==180*5 and len(r['per_task'])==180*5*2
    assert len(r['stability'])==180
    assert r['best']['candidate']=='l00/K/cosine_distance'
    assert r['best']['tasks_positive']==2 and r['best']['reliable_auroc']==1
    assert r['best']['reliable_ap']==1 and r['best']['stale_ap']==1


def good_trace():
    return dict(prefill=[dict(tokens=294,current_tokens=98,current_cannot_see_future=True,future_can_see_all=True)],
        action=[dict(key_shapes=[[1,98,3072]]*30,value_shapes=[[1,98,3072]]*30,mask_shape=[32,130]) for _ in range(10)])


@pytest.mark.parametrize('error',['extra_prefill','future_keys','mask_leak','nfe','action_mask'])
def test_runtime_trace_rejects_wrong_path(error):
    t=good_trace();verify_trace(t)
    if error=='extra_prefill':t['prefill']*=2
    elif error=='future_keys':t['action'][0]['key_shapes'][0]=[1,294,3072]
    elif error=='mask_leak':t['prefill'][0]['current_cannot_see_future']=False
    elif error=='nfe':t['action'].pop()
    else:t['action'][0]['mask_shape']=[32,326]
    with pytest.raises(ValueError):verify_trace(t)


def test_archive_lossless_and_refuses_overwrite(tmp_path):
    tensor=torch.arange(16,dtype=torch.bfloat16).reshape(2,2,2,2)
    item=archive(tmp_path/'a.pt',tensor,['suite',0,0,1],'future1',71)
    loaded=torch.load(tmp_path/'a.pt',weights_only=True)
    assert torch.equal(tensor,loaded['kv']) and len(item['sha256'])==64
    with pytest.raises(FileExistsError):archive(tmp_path/'a.pt',tensor,[],'future1',71)
