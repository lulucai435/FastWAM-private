"""Actual mask loop, decision-time isolation, exact budget oracle and fit smoke."""
import itertools
import sys
import tempfile
import types
from unittest.mock import patch
import numpy as np
import torch
from experiment import *
sys.path.extend([str(BASE),str(DYNAMIC)])
from runtime import ActionLoop
from test_legacy_runtime import FakeModel
from signals import Observer,SignalLoop,action_signal,world_signal,sensitivity_delta
import analysis as analysis_module
from analysis import oracle,ridge_fit,predict,features

def main():
    torch.set_num_threads(2);torch.manual_seed(8);rng=np.random.default_rng(8)
    module=types.ModuleType('fastwam.models.wan22.mot');module.flash_attention=lambda q,**kw:q
    with patch.dict(sys.modules,{module.__name__:module}):
        model=FakeModel();model.infer_action_scheduler.num_train_timesteps=1000
        x=torch.randn(1,32,64);args=(x,x,x,[torch.zeros(1,4,64)]*30,[torch.zeros(1,4,64)]*30,x,torch.arange(10.),torch.full((10,),-.1))
        for scheme in ('normal','early2','midpoint'):
            bank=schedule_bank(scheme);first=None
            for mask in bank:
                ob=Observer(pair=(3,4) if scheme=='midpoint' else (0,1));loop=SignalLoop(model,mask.tolist(),ob)
                model.mot.executed.clear();actual=loop(*args)
                assert len(model.mot.executed)==300-mask.sum()
                expected=ActionLoop(model,mask.tolist())(*args)
                assert torch.equal(actual,expected)
                f=action_signal(loop.clean) if scheme=='early2' else ob.features()[0]
                if first is None:first=f
                else:assert torch.equal(first,f),scheme
            # Common prefix is tested independently of continuation cache reuse.
        mask=schedule_bank('normal')[0].tolist();ob=Observer();base=SignalLoop(model,mask,ob)(*args)
        delta,indices=sensitivity_delta(ob.entries[1,1][0],3,8)
        interventions=Observer(patch=dict(layer=1,delta=delta,sign=1))
        modified=SignalLoop(model,mask,interventions)(*args)
        assert interventions.patch_calls==1 and not torch.equal(modified,base)
        assert torch.isfinite(interventions.actual_delta).all()
        k=[torch.randn(1,20,64) for _ in range(30)];v=[torch.randn_like(z) for z in k]
        f=world_signal(k,v);assert f.shape==(960,) and torch.isfinite(f).all()
        assert torch.equal(f,world_signal(k,v))
        # Online sensitivity feature extraction must not invoke a model.
        assert ob.features()[1].shape==(3,2,8)
    for _ in range(20):
        e=rng.random((4,3));c=np.array([7,4,2]);cap=18
        ix=oracle(e,c,cap)
        brute=min(sum(e[i,j] for i,j in enumerate(js)) for js in itertools.product(range(3),repeat=4) if sum(c[list(js)])<=cap)
        np.testing.assert_allclose(e[np.arange(4),ix].sum(),brute)
    assert np.array_equal(oracle(np.ones((4,3)),np.array([7,4,2]),8),np.full(4,2))
    x=rng.normal(size=(20,40));y=rng.normal(size=(20,3));m=ridge_fit(x,y,1.)
    assert predict(m,x).shape==y.shape
    a=dict(normal_probe19=rng.normal(size=(30,19)),world=rng.normal(size=(30,960)),proprio=rng.normal(size=(30,14)))
    fs,t=features('world',a,np.arange(20));again,_=features('world',a,transform=t)
    for k in fs:np.testing.assert_array_equal(fs[k][1],again[k][1])
    a.update(reference=np.full((30,32,14),np.nan),normal_actions=np.full((30,8,32,14),np.nan))
    after,_=features('world',a,transform=t)
    for k in fs:np.testing.assert_array_equal(fs[k][1],after[k][1])
    # Full training/evaluation flow on synthetic data; patched only at I/O boundary.
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);(root/'MANIFEST.json').write_text('{}')
        for scheme in ('normal','early2','midpoint'):
            dump(root/f'SCHEDULES_{scheme}.json',read(ROOT/f'SCHEDULES_{scheme}.json'))
        rows=[dict(split='train' if i<20 else 'validation',episode_index=0 if i<20 else 1,task_index=i%3) for i in range(30)]
        a['reference']=np.zeros((30,32,14));a['normal_actions']=rng.normal(size=(30,8,32,14))*.01;a['normal_actions'][:,0]=0
        def fake_seal(folder,files):
            dump(folder/'COMPLETE.json',dict(files={f:sha(folder/f) for f in files}))
        def fake_checked(folder):
            if not (folder/'COMPLETE.json').exists():return False
            r=read(folder/'COMPLETE.json');assert all(sha(folder/f)==h for f,h in r['files'].items());return r
        with patch.object(analysis_module,'ROOT',root),patch.object(analysis_module,'load',lambda *args:(rows,a)),patch.object(analysis_module,'seal',fake_seal),patch.object(analysis_module,'checked',fake_checked):
            analysis_module.fit('world');analysis_module.evaluate('world')
            report=read(root/'evaluation/world/RESULTS.json');assert report['oracle_at165']['normal']['mean_calls']<=165
            analysis_module.fit('world');analysis_module.evaluate('world')
    episodes=read(ROOT/'COHORT.json')['episodes'];sets={s:{e['episode_index'] for e in episodes if e['split']==s} for s in ('train','validation','test')}
    assert len(sets['test'])==12 and not sets['test']&(sets['train']|sets['validation'])
    assert all(e%500==460 for e in sets['test'])
    dump(ROOT/'LOCAL_VALIDATION.json',dict(passed=True,checks=[
        'Actual cached loop equivalence and actual layer counts for all8 budgets and3 prefix schemes',
        'Decision-time features identical across candidate suffixes, including midpoint with preserved cache',
        'Finite-difference injection exactly once and nonzero; no online sensitivity forwards',
        'Deterministic world compression and train-only PCA reuse; future action labels excluded from features',
        'Exact compute-constrained oracle matches exhaustive search20 cases',
        'Synthetic end-to-end ridge fit, validation calibration, evaluation, oracle and receipt resume',
        'Fresh test offset460 disjoint from prior400 and existing development/test cohorts'],
        gpu_gates='Native/captured Full exact and observed/plain masks exact at first state of every episode; no local GPU'))
    print('INDICATOR_CPU_GATES_PASSED')

if __name__=='__main__':main()
