"""CPU gates for the actual residual loop, grouped features and split isolation."""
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
from observations import Observer,energy_match,quantized_energy_match
from representations import ridge_fit,ridge_predict,calibrate_penalty,allocation,feature_families
from vendor.bsf import VanillaBSF

def main():
    torch.set_num_threads(2);torch.manual_seed(7)
    plans=read(DYNAMIC/'SCHEDULES.json')['budgets']
    module=types.ModuleType('fastwam.models.wan22.mot');module.flash_attention=lambda q,**kw:q
    with patch.dict(sys.modules,{module.__name__:module}):
        model=FakeModel();x=torch.randn(1,32,14)
        args=(x,x,x,[torch.zeros(1,1,14)]*30,[torch.zeros(1,1,14)]*30,x,torch.arange(10.),torch.full((10,),-.1))
        prefix=None
        for budget,calls in [(0,300),(25,232),(50,165),(75,97)]:
            mask=plans[str(budget)]['mask'];model.mot.executed.clear()
            baseline=ActionLoop(model,mask=mask)(*args);assert len(model.mot.executed)==calls
            obs=Observer();actual=ActionLoop(model,mask=mask,observer=obs)(*args)
            assert torch.equal(actual,baseline),'Observation changes actual cached loop'
            p,f=obs.features()
            if prefix is None:prefix=(p,f)
            else:assert np.array_equal(prefix[0],p) and np.array_equal(prefix[1],f)
            noop=Observer(lambda current:current.clone())
            assert torch.equal(ActionLoop(model,mask=mask,observer=noop)(*args),baseline)
            assert noop.patch_calls==1
        changed=Observer(lambda current:current+.01)
        actual=ActionLoop(model,mask=plans['50']['mask'],observer=changed)(*args)
        baseline=ActionLoop(model,mask=plans['50']['mask'])(*args)
        assert not torch.equal(actual,baseline) and changed.patch_calls==1
        p,f=changed.features();assert np.array_equal(prefix[0],p) and np.array_equal(prefix[1],f)
        # The observer must not alter the residual already stored by ActionLoop.
        before=torch.ones(1,32,14);after=before+2;residual=after-before;original=residual.clone()
        Observer(lambda current:current+3)(*PATCH_SITE,before,after,residual,False)
        assert torch.equal(residual,original)
    a=torch.randn(1,32,14);b=torch.randn_like(a)
    matched=energy_match(a,b)
    torch.testing.assert_close(matched.norm(dim=-1),b.norm(dim=-1))
    assert torch.count_nonzero(energy_match(a,torch.zeros_like(b)))==0
    current=torch.randn_like(a).bfloat16();target=(current.float()+b*.1).bfloat16().float()-current.float()
    q=quantized_energy_match(current,a,target)
    assert q.dtype==current.dtype and torch.isfinite(q).all()
    # Real official BSF backward/update and weights-only resume, with group selection.
    for size,groups,k in [(3,4,2),(1,12,6)]:
        net=VanillaBSF(8,groups,size,k);opt=torch.optim.Adam(net.parameters(),lr=.01)
        data=torch.randn(64,8);initial=None
        for step in range(50):
            loss,_=net.loss(data,data);initial=float(loss) if initial is None else initial
            opt.zero_grad();loss.backward();opt.step()
        assert float(loss)<initial
        code=net.encode(data);mask=net.scores(net.pre(data))>=net.batchtopk_threshold
        assert torch.count_nonzero(code[~mask])==0
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'weights.pt';torch.save(net.state_dict(),p)
            restored=VanillaBSF(8,groups,size,k);restored.load_state_dict(torch.load(p,weights_only=True))
            assert torch.equal(net.encode(data),restored.encode(data))
    rng=np.random.default_rng(7);x=rng.normal(size=(20,40));y=rng.normal(size=(20,3))
    model=ridge_fit(x,y,2.);z=(x-model['mean'])/model['scale']
    direct=np.linalg.solve(z.T@z+2*np.eye(40),z.T@(y-y.mean(0)))
    np.testing.assert_allclose(np.asarray(model['coef']),direct,atol=1e-10)
    risk=np.tile([0.,.001,.004,.01],(20,1));c=calibrate_penalty(risk)
    assert np.mean(np.array([300,232,165,97])[allocation(risk,c['penalty'])])==c['validation_mean_layer_calls']
    # Router features cannot read completed actions or later-step activations.
    class FakeRep:
        def pooled(self,t):return torch.cat([t.mean(-2),t.std(-2,unbiased=False)],dim=-1)
    arrays=dict(prefix=rng.normal(size=(3,3,32,8)).astype('float32'),probe19=rng.normal(size=(3,19)))
    with patch('representations.load_rep',lambda *a:FakeRep()):
        first=feature_families(arrays,'cpu')
        arrays.update(actions=np.full((3,4,32,14),np.nan),targets=np.full((3,4,32,8),np.nan))
        second=feature_families(arrays,'cpu')
        for k in first:np.testing.assert_array_equal(first[k],second[k])
    cohort=read(ROOT/'COHORT.json')['episodes'];sets={split:{e['episode_index'] for e in cohort if e['split']==split} for split in ['train','validation','test']}
    assert all(len(s)==12 for s in sets.values())
    assert not sets['train']&sets['validation'] and not sets['test']&(sets['train']|sets['validation'])
    assert all(e%500==400 for e in sets['test'])
    dump(ROOT/'LOCAL_VALIDATION.json',dict(passed=True,checks=[
        'Actual cached action loop unchanged by observer at all4 budgets; expected call counts',
        'Budget-invariant prefix; exactly one patch site; interventions do not change earlier prefix',
        'Stream-only patch leaves that layer cached residual unchanged',
        'Per-token energy matching and BF16 finite rounding handling',
        'Official BSF/SAE forward, backward, optimization and weights-only reload equivalence',
        'Dual ridge agrees with primal solve',
        'Router feature API ignores all completed actions and future activations',
        'Train/validation/test episode isolation and fresh offset400 heldout'],
        gpu_gates='Worker CUDA check plus same-input observer/native/archived-backend comparisons; no GPU locally'))
    print('PILOT_CPU_GATES_PASSED',flush=True)

if __name__=='__main__':main()
