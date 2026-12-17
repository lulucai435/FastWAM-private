"""CPU semantic tests: exact continuation, causal features, reset, and work counts."""
import sys
import types
import itertools
import numpy as np
import torch
from common import ROOT,BASE,BUDGETS,dump
sys.path.append(str(BASE))
from prepare import solve,quotas
from protocol import optimal_updates,schedule_score


def main():
    # Exercise the actual segmentation implementation on deterministic residual
    # blocks without CUDA, rather than merely mirroring its output assertions.
    module=types.ModuleType('fastwam.models.wan22.mot')
    module.flash_attention=lambda q,k,v,num_heads,ctx_mask:q*.03+v.mean(1,keepdim=True)*.01
    saved=sys.modules.get(module.__name__);sys.modules[module.__name__]=module
    from runtime import ActionLoop
    from online_runtime import Segments,metric_tensor,OnlineRouter
    class Expert:
        blocks=list(range(30))
        def prepare(self,action_tokens,timestep,context,context_mask):
            return action_tokens,None,timestep,context,context_mask,torch.zeros(1)
        def post(self,x):return x*.07
    class Mot:
        num_layers=30;num_heads=1
        def __init__(self):self.calls=0
        def _build_expert_attention_io(self,expert,block,x,freqs,t_mod):
            self.calls+=1
            return x,x*.8,x*.6,x,torch.tensor(.5),t_mod,torch.tensor(1.),torch.tensor(block+.1),None
        def _apply_expert_post_block_tensor(self,block,residual_x,mixed_attn_out,gate_msa,shift_mlp,scale_mlp,gate_mlp,context,context_mask):
            return residual_x+mixed_attn_out*.02+context.mean()*.001+shift_mlp*.0003+block*.00001
    class Scheduler:
        def step(self,pred,dt,x):return x+pred*dt
    model=types.SimpleNamespace(action_expert=Expert(),mot=Mot(),infer_action_scheduler=Scheduler(),device='cpu')
    torch.manual_seed(151)
    args=(torch.randn(1,8,4),torch.randn(1,3,4),torch.ones(1,3,dtype=torch.bool),
        [torch.randn(1,5,4) for _ in range(30)],[torch.randn(1,5,4) for _ in range(30)],
        torch.ones(1,8,13,dtype=torch.bool),torch.linspace(1,.1,10),torch.full((10,),-.1))
    rng=np.random.default_rng(20261025);sim=rng.normal(size=(30,10,10));plans={}
    for budget in BUDGETS:
        mask,_=solve(sim,budget);plans[str(budget)]=dict(mask=mask.tolist())
        assert np.array_equal((~mask).sum(0),quotas(budget))
        assert not mask[0].any() and not mask[1,:3].any() and not mask.all(1).any()
        expected=ActionLoop(model,mask=mask,compiled=False)(*args)
        segments=Segments(model,compiled=False);model.mot.calls=0
        prefix=segments.prefix(*args);assert model.mot.calls==33
        actual=segments.suffix(mask)(prefix[:-1],*args[1:])
        assert model.mot.calls==int((~mask).sum()),('duplicated or missing compute',budget)
        assert torch.equal(actual,expected),('continuation mismatch',budget)
    # Exhaustive validation of the forced-prefix interval objective.
    for count in (2,3,5):
        tail,_=optimal_updates(sim[0,1:,1:],count-1)
        value=schedule_score(sim[0],[0,*[t+1 for t in tail]])
        exact=max(schedule_score(sim[0],[0,1,*rest]) for rest in itertools.combinations(range(2,10),count-2))
        assert abs(value-exact)<1e-10
    collected={}
    def observer(step,layer,before,after,residual,skip):
        if step<2 and layer<3:collected[step,layer]=(after.clone(),residual.clone())
    ActionLoop(model,observer=observer)(*args)
    h0=tuple(collected[0,l][0] for l in range(3));r0=tuple(collected[0,l][1] for l in range(3))
    h1=tuple(collected[1,l][0] for l in range(3));r1=tuple(collected[1,l][1] for l in range(3))
    prefix=Segments(model,compiled=False).prefix(*args)
    assert torch.equal(prefix[-1],metric_tensor(h0,r0,h1,r1))
    router=OnlineRouter(model,plans,lambda f,t:50,compiled=False)
    for budget,scale in [(75,1.),(0,-1.),(25,.3),(50,2.),(75,1.)]:
        changed=(args[0]*scale,*args[1:]);router.force_budget=budget
        actual=router(*changed)
        expected=ActionLoop(model,mask=plans[str(budget)]['mask'])(*changed)
        assert torch.equal(actual,expected),'State/cache leaks across calls'
    if saved is None:del sys.modules[module.__name__]
    else:sys.modules[module.__name__]=saved
    from risk_selector import Selector
    artifact=dict(model=dict(kind='ridge',fit=dict(mean=[0.]*19,scale=[1.]*19,coef=np.zeros((19,7)).tolist(),
        center=np.log([.001,.002,.003,.004,.006,.008,.02]).tolist()),log_margin=[0.]*7),
        layer_calls=[300,232,192,165,138,124,111,97])
    selector=Selector(artifact)
    assert selector(np.zeros(19),.005)==60
    assert selector(np.zeros(19),1e-9)==0
    dump(ROOT/'LOCAL_VALIDATION.json',dict(passed=True,checks=[
        'Actual segmented CPU runtime equals unsplit runtime at all8 budgets',
        'Exactly33 prefix layer calls; no duplicate prefix work',
        'Exact per-layer budgets and mandatory prefix preserved',
        'Forced-prefix ACS objective agrees with exhaustive search',
        'Causal probe features equal observed prefix in full trajectory',
        'Alternating budgets and changed inputs do not leak cached residuals',
        'Task-independent selector returns valid budget and Full fallback']))
    print('RUNTIME_SEMANTIC_TESTS_PASSED',flush=True)


if __name__=='__main__':main()
