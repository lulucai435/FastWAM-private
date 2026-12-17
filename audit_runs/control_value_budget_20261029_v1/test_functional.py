"""CPU checks for scale/coordinate integrity and causal-prefix observer behavior."""
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

from functional_helpers import (PrefixObserver, decoder_directions, central_response,
                                quadratic_matrix, drift_features)


def main():
    torch.manual_seed(20261029)
    # Nonorthogonal decoder, unequal row norms, and nonunit representation scale.
    class Rep:
        kind = 'bsf'
        scale = torch.tensor(3.7)
        class Model:
            W_dec = torch.randn(96,16) * torch.linspace(.2,3.,96)[:,None]
        model = Model()
    rep = Rep()
    u, rms = decoder_directions(rep)
    decoder = rep.model.W_dec * rep.scale
    np.testing.assert_allclose((u*rms[:,None]).numpy(),decoder.numpy(),rtol=1e-6)
    output_map = torch.randn(16,112,dtype=torch.float64)
    h = torch.randn(1,32,16,dtype=torch.float64)
    def output(x):
        return x.mean((0,1)) @ output_map
    derivatives = []
    for direction in u.double():
        answers = []
        for eps in (.01,.005,.02):
            perturbation = eps*direction[None,None,:].expand_as(h)
            derivative, detail = central_response(output(h+perturbation),output(h-perturbation),perturbation,-perturbation,direction)
            np.testing.assert_allclose(derivative.numpy(),(direction@output_map).numpy(),rtol=1e-10,atol=1e-10)
            assert detail['off_direction_fraction'] < 1e-12
            answers.append(derivative.numpy())
        np.testing.assert_allclose(answers[0],answers[1],atol=1e-10)
        np.testing.assert_allclose(answers[0],answers[2],atol=1e-10)
        derivatives.append(answers[0])
    q = quadratic_matrix(derivatives)
    delta_code = np.random.default_rng(2).normal(size=96)
    coefficient = delta_code*rms.numpy()
    predicted_mse = coefficient@q@coefficient
    physical_delta = torch.as_tensor(delta_code,dtype=torch.float64)@decoder.double()
    exact_mse = float((physical_delta@output_map).square().mean())
    np.testing.assert_allclose(predicted_mse,exact_mse,rtol=2e-7)
    assert np.linalg.eigvalsh(q).min() > -1e-10
    # BF16 perturbs the direction. Diagnostics measure the actual displacement.
    before = torch.randn(1,32,16).to(torch.bfloat16)
    direction = u[0].reshape(1,1,-1)
    plus = (before.float()+.01*direction).to(torch.bfloat16).float()-before.float()
    minus = (before.float()-.01*direction).to(torch.bfloat16).float()-before.float()
    _, detail = central_response(output(plus.double()),output(minus.double()),plus,minus,direction)
    assert detail['actual_central_projection'] > 0 and detail['off_direction_fraction'] > 0
    # A read-only observer never changes stream/cache and ignores future states.
    after = before.clone()
    residual = before.clone()
    obs = PrefixObserver()
    obs(0,2,before,after,residual,False)
    torch.testing.assert_close(after,before,rtol=0,atol=0)
    torch.testing.assert_close(residual,before,rtol=0,atol=0)
    obs(5,20,before,after,residual,False)
    assert set(obs.entries)=={(0,2)}
    patch_observer = PrefixObserver(patch=.01*direction)
    patch_observer(1,2,before,after,residual,False)
    assert patch_observer.patch_calls == 1
    torch.testing.assert_close(residual,before,rtol=0,atol=0)
    assert not torch.equal(after,before)
    # Main pooled score has the same coordinates as the measured uniform mode.
    z0 = torch.zeros(32,96)
    z1 = torch.tensor(delta_code,dtype=torch.float32).repeat(32,1)
    codes = {k:torch.stack([z0,z1]) for k in ('bsf','sae','pca')}
    features = drift_features(torch.zeros(19),codes,rms,torch.tensor(q,dtype=torch.float32))
    np.testing.assert_allclose(float(features['feature_bsf_qfull'][-1])**2,exact_mse,rtol=2e-6)
    assert features['feature_bsf_unweighted'].shape==(595,)
    assert features['feature_bsf_qtoken_proxy'].shape==(22,)
    from trial import BASE, DYNAMIC, read
    sys.path.extend([str(BASE),str(DYNAMIC)])
    from runtime import ActionLoop
    from test_legacy_runtime import FakeModel
    from functional_collect import run
    flash = types.ModuleType('fastwam.models.wan22.mot')
    flash.flash_attention = lambda q,**kw:q
    plans = read(DYNAMIC/'SCHEDULES.json')['budgets']
    with patch.dict(sys.modules,{flash.__name__:flash}):
        model = FakeModel()
        x = torch.randn(1,32,14)
        args = (x,x,x,[torch.zeros(1,1,14)]*30,[torch.zeros(1,1,14)]*30,
                x,torch.arange(10.),torch.full((10,),-.1))
        prefix = None
        for budget,calls in [(0,300),(25,232),(50,165),(75,97)]:
            mask = plans[str(budget)]['mask']
            observer = PrefixObserver()
            model.mot.executed.clear()
            actual = run(model,args,mask,observer)
            assert len(model.mot.executed)==calls
            expected = ActionLoop(model,mask)(*args)
            assert torch.equal(actual,expected)
            current = torch.stack([observer.entries[t,l][0] for t in (0,1) for l in range(3)])
            if prefix is None:
                prefix = current
            else:
                assert torch.equal(prefix,current)
        observer = PrefixObserver(patch=torch.full_like(x,.01))
        altered = run(model,args,plans['0']['mask'],observer)
        assert observer.patch_calls==1 and not torch.equal(altered,run(model,args,plans['0']['mask']))
    result = dict(passed=True, checks=[
        'Nonorthogonal decoder with unequal norms and nonunit scale maps Q to actual action MSE',
        'Finite-difference half/base/double scales agree on known linear continuation',
        'BF16 actual central projection and off-direction distortion measured',
        'Observer preserves hidden/cache without patch and excludes future states',
        'Offline stream patch leaves cached residual explicit and unchanged',
        'Matched pooled Q feature agrees with uniform-mode action error',
        'Actual mask runtime: observer equality,300/232/165/97 call counts,and identical prefix across budgets'])
    print(json.dumps(result,indent=2))
    Path(__file__).with_name('FUNCTIONAL_VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
