"""CPU orchestration check using the actual frozen ACS loop on a tiny model.

This does not replace the real-model GPU equality gate. It catches stateful
two-plan routing, split-cache, hook, and fixed/random control regressions.
"""
import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent
torch.set_num_threads(1)
torch.manual_seed(7)


def flash_attention(q, k, v, num_heads, ctx_mask):
    def split(value):
        return value.reshape(value.shape[0], value.shape[1], num_heads, -1).transpose(1, 2)
    result = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=ctx_mask)
    return result.transpose(1, 2).reshape(q.shape)


# Preserve the actual production ActionLoop implementation while replacing only
# model dependencies unavailable in this standalone CPU process.
sys.modules['legacy_runtime'] = types.SimpleNamespace(ActionLoop=object, GraphLoop=object,
                                                      TimedLoop=object, adapt_infer=None)
sys.modules['protocol'] = types.SimpleNamespace(validate_mask=lambda m: tuple(tuple(bool(x) for x in row) for row in m))
sys.modules['fastwam.models.wan22.mot'] = types.SimpleNamespace(flash_attention=flash_attention)
spec = importlib.util.spec_from_file_location('runtime', AUDITS/'action_residual_acs_20261019_v1/runtime.py')
runtime = importlib.util.module_from_spec(spec); sys.modules['runtime'] = runtime; spec.loader.exec_module(runtime)
sys.path.insert(0, str(ROOT))
from runtime_router import Router
from live_probe import FirstStepCapture


class Expert:
    def __init__(self): self.blocks = [types.SimpleNamespace(index=i) for i in range(30)]
    def prepare(self, action_tokens, timestep, context, context_mask):
        return F.pad(action_tokens, (0, 34)), timestep, timestep, context, context_mask, None
    def post(self, x): return x[..., :14]


class Mot:
    num_layers = 30
    num_heads = 24
    def __init__(self, action, video): self.action, self.video = action, video
    def _build_expert_attention_io(self, expert, block, x, freqs, t_mod):
        return x*.2+block.index*.001, x*.3+block.index*.002, x*.5, x, t_mod, t_mod, t_mod, t_mod, False
    def _apply_expert_post_block_tensor(self, block, residual_x, mixed_attn_out, gate_msa,
                                      shift_mlp, scale_mlp, gate_mlp, context, context_mask):
        return residual_x+.01*mixed_attn_out
    def _prefill_video_cache_tensor_core(self, video_tokens, video_freqs, video_t_mod,
                                        video_context, video_context_mask, video_attention_mask,
                                        capture_pooled_features):
        x=video_tokens; keys=[]; values=[]
        for block in self.video.blocks:
            q,k,v,*_=self._build_expert_attention_io(expert=self.video,block=block,x=x,freqs=video_freqs,t_mod=video_t_mod)
            mixed=flash_attention(q,k,v,24,video_attention_mask)
            x=x+.01*mixed
            keys.append(k);values.append(v)
        return keys, values, []
    def prefill_video_cache_tensor(self, video_tokens, video_freqs, video_t_mod,
                                   video_context, video_context_mask, video_attention_mask):
        k,v,_=self._prefill_video_cache_tensor_core(video_tokens,video_freqs,video_t_mod,
            video_context,video_context_mask,video_attention_mask,False)
        return k,v


class Scheduler:
    num_train_timesteps=1000
    def step(self,pred,delta,latents): return latents+delta*pred


class Model:
    def __init__(self):
        self.action_expert=Expert();self.video_expert=Expert()
        self.mot=Mot(self.action_expert,self.video_expert)
        self.infer_action_scheduler=Scheduler();self.device='cpu'


def args_for(model, seed):
    generator=torch.Generator().manual_seed(seed)
    context=torch.randn(1,2,48,generator=generator);cm=torch.ones(1,2,dtype=torch.bool)
    k,v=model.mot.prefill_video_cache_tensor(torch.randn(1,120,48,generator=generator),None,
        torch.ones(1),context,cm,torch.ones(120,120,dtype=torch.bool))
    mask=torch.ones(32,152,dtype=torch.bool);mask[:8,0]=False
    return (torch.randn(1,32,14,generator=generator),context,cm,k,v,mask,
            torch.linspace(1000,100,10),torch.full((10,),-.1))


def main():
    original_sync=torch.cuda.synchronize;torch.cuda.synchronize=lambda:None
    try:
        model=Model();router=Router(model,schedules_path=AUDITS/'low97_rescue_20261112_v2/SCHEDULES.json')
        base=dict(task='toy',scene_seed=123,first_budget=165,random_high_probability=.34375)
        for controller,budgets in [('fixed97',[97,97]),('fixed165',[165,165]),('cold97',[165,97])]:
            router.reset(dict(base,controller=controller))
            for i,budget in enumerate(budgets):
                args=args_for(model,100+i);actual=router(*args);expected=router.reference[budget](*args)
                assert torch.equal(actual,expected)
                assert router.last['layer_calls']==budget and router.last['actual_layer_visits']==300
                assert router.last['signal_evaluated'] is False and router.last['totalfeature_ms']==0
                assert router.last_features is None and router.previous_bank is None
        for probability,budgets in [(0.,[165,97]),(1.,[165,165])]:
            router.reset(dict(base,controller='random',random_high_probability=probability))
            for i,budget in enumerate(budgets):
                args=args_for(model,100+i);actual=router(*args)
                assert torch.equal(actual,router.reference[budget](*args))
                if i: assert router.last['random_high_probability']==probability
        router.reset(dict(base,controller='cluster'))
        real_gate=router.gate_model
        decisions=[]
        def alternate(vector):
            assert vector.shape==(681,) and np.isfinite(vector).all()
            budget=97 if not decisions else 165;decisions.append(budget)
            return dict(budget=budget,score=.2 if budget==97 else .8,cluster=0,
                        coordinate=[0.,0.,0.],squared_distances=[0.,1.,2.])
        router.gate_model=types.SimpleNamespace(predict=alternate)
        for i,budget in enumerate([165,97,165]):
            args=args_for(model,100+i);actual=router(*args)
            assert torch.equal(actual,router.reference[budget](*args))
            assert router.last['budget']==router.last['layer_calls']==budget
            assert router.last['history_valid']==bool(i)
            assert router.last['signal_evaluated']==bool(i)
            assert router.last['prefix_calls']==30 and router.last['suffix_calls']==budget-30
            assert router.plan_index==i+1 and router.previous_bank is not None
            if i: assert router.last_features.shape==(681,) and router.last['gate_score'] in (.2,.8)
        assert decisions==[97,165]
        router.gate_model=real_gate
        router.reset(dict(base,controller='cluster'))
        assert router.previous_bank is None and router.plan_index==0
        router.warming=True;args=args_for(model,100);router(*args);router.warming=False
        assert router.gate['passed'] and router.plan_index==0 and router.previous_bank is None
        assert router.gate['budgets']['97']['actual_layer_calls']==97
        assert router.gate['budgets']['165']['actual_layer_calls']==165
        native=model.mot._build_expert_attention_io
        try:
            with FirstStepCapture(model,args[3],args[5]):raise RuntimeError('Injected exception')
        except RuntimeError:pass
        assert model.mot._build_expert_attention_io==native
        checks=dict(status='passed',scope='CPU tiny model with actual frozen ActionLoop implementation',
            fixed_arms_native_equal=True,two_plan_random_extremes_equal=True,
            cluster_three_plan_native_equal=True,cluster_history_and_budget_switch=True,
            first_budget_parameterized=True,actual_calls=[97,165],first_calls=30,
            no_extra_signal_blocks=True,reset_clears_history=True,warm_does_not_commit=True,
            first_step_hook_exception_restored=True,real_model_gpu_check_still_required=True)
        (ROOT/'CPU_RUNTIME_CHECKS.json').write_text(json.dumps(checks,indent=2)+'\n')
        print(json.dumps(checks,indent=2))
    finally:torch.cuda.synchronize=original_sync


if __name__=='__main__':main()
