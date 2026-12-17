"""CPU correctness gates: native arithmetic, cache reset, true branches, ACS optimum."""
import ast
import itertools
from pathlib import Path
from types import MethodType
import numpy as np
import torch
from cache_runtime import Cache, Collector, instrument_tree, action_only_inference
from bac_schedule import optimal_updates
from run_experiment import schedules


class Toy:
    def process_joint_attention(self, video_tokens, action_tokens, vm, am, layer_idx, ab, und_tokens, ub):
        video_tokens = video_tokens + video_tokens * .1
        action_tokens = action_tokens + action_tokens * .2
        und_tokens = und_tokens + und_tokens * .3
        return video_tokens, action_tokens, und_tokens

    def process_cross_attention(self, video_tokens, params, layer_idx, context):
        cross_out = torch.full_like(video_tokens, .5)
        return video_tokens + cross_out

    def process_ffn(self, video_tokens, modulation, layer_idx):
        with torch.no_grad():
            return video_tokens + video_tokens * .05


class Decode:
    def decode_video(self, video_latent):return video_latent*3


class Policy:
    def __init__(self):self.video_model=Decode()
    def inference_step(self, x):
        video_latent=x+1
        action_latent=x*2
        with torch.no_grad():
            decoded_frames=self.video_model.decode_video(video_latent)
            predicted_frames=decoded_frames+5
        predicted_actions=action_latent.float()
        return predicted_frames,predicted_actions


def forward(module, value):
    outputs=[]
    for t in range(10):
        v=torch.full((2,4),value+t,dtype=torch.float32);a=v*2;u=v*3
        for l in range(30):
            v,a,u=module.process_joint_attention(v,a,None,None,l,None,u,None)
            v=module.process_cross_attention(v,None,l,None)
            v=module.process_ffn(v,None,l)
        outputs.append(torch.stack([v,a,u]))
    return torch.stack(outputs)


def main():
    torch.set_num_threads(1)
    source=Path(__file__).resolve().parent.parent/'next_wam_20261022_v1/motus_source/inference/robotwin/Motus/models/motus.py'
    text=source.read_text();tree=ast.parse(text)
    vm=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='VideoModule')
    for name,kind in [('process_joint_attention','joint'),('process_cross_attention','cross'),('process_ffn','ffn')]:
        fn=next(n for n in vm.body if isinstance(n,ast.FunctionDef) and n.name==name)
        instrument_tree(ast.get_source_segment(text,fn),kind)
    toy=Toy();native=forward(toy,1)
    collector=Collector()
    with Cache(toy,observer=collector) as cache:
        actual=forward(toy,1);cache.verify()
    assert torch.equal(native,actual)
    sim,branches=collector.statistics()
    assert sim.shape==(30,3,10,10) and branches.shape==(30,3,10,10)
    mask=np.ones((10,30,3),dtype=bool);mask[0]=False
    with Cache(toy,mask) as cache:
        a=forward(toy,1);cache.verify()
        cache.begin();b=forward(toy,7);cache.verify()
        cache.begin();c=forward(toy,1);cache.verify()
    assert torch.equal(a,c) and not torch.equal(a,b) and not torch.equal(a,native)
    # Output subtraction would lose this .5 branch because BF16 rounds 1024+.5 to 1024.
    with Cache(toy) as cache:
        x=torch.full((2,4),1024,dtype=torch.bfloat16)
        out=toy.process_cross_attention(x,None,0,None)
        assert torch.equal(x,out) and torch.equal(cache.cache[(0,1)][0],torch.full_like(x,.5))
    policy=Policy();x=torch.tensor([2.]);frames,actions=policy.inference_step(x)
    fn,_=action_only_inference(Policy.inference_step);policy.inference_step=MethodType(fn,policy)
    empty,actual=policy.inference_step(x)
    assert empty is None and torch.equal(actions,actual) and torch.equal(policy._last_video_latent,x+1)
    rng=np.random.default_rng(1)
    for n in range(2,7):
        for m in range(1,n+1):
            matrix=rng.normal(size=(n,n))
            def score(updates):return sum(matrix[max(j for j in updates if j<=t),t] for t in range(n))
            actual=optimal_updates(matrix,m)
            best=max(score((0,)+c) for c in itertools.combinations(range(1,n),m-1))
            assert abs(score(actual)-best)<1e-10
    plans=schedules(np.broadcast_to(np.eye(10),(30,3,10,10)))
    assert len(plans)==9
    for plan in plans.values():
        mask=np.array(plan['mask']);assert not mask[0].any()
        assert mask.sum(axis=(0,1)).tolist()==plan['skip_calls_by_kind']
    print('PASS: real-source AST targets, exact fresh path, true BF16 residual, per-input reset, decode removal, exhaustive ACS optimum, schedule budgets')


if __name__=='__main__':main()
