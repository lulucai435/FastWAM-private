"""Actual frozen ActionLoop, tiny CPU model: paired rollback and pooling gates."""
import importlib.util
import json
from pathlib import Path
import sys
import types

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent
torch.set_num_threads(1)


def flash_attention(q, k, v, num_heads, ctx_mask):
    def split(x): return x.reshape(x.shape[0], x.shape[1], num_heads, -1).transpose(1, 2)
    result = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=ctx_mask)
    return result.transpose(1, 2).reshape(q.shape)


sys.modules['legacy_runtime'] = types.SimpleNamespace(ActionLoop=object, GraphLoop=object, TimedLoop=object, adapt_infer=None)
sys.modules['protocol'] = types.SimpleNamespace(validate_mask=lambda x: tuple(tuple(bool(v) for v in row) for row in x))
sys.modules['fastwam.models.wan22.mot'] = types.SimpleNamespace(flash_attention=flash_attention)
spec = importlib.util.spec_from_file_location('runtime', AUDITS/'action_residual_acs_20261019_v1/runtime.py')
runtime = importlib.util.module_from_spec(spec); sys.modules['runtime'] = runtime; spec.loader.exec_module(runtime)
from quality_probe import QualityRunner, hidden_pool, world_pool


class Expert:
    def __init__(self): self.blocks = [types.SimpleNamespace(index=i) for i in range(30)]
    def prepare(self, action_tokens, timestep, context, context_mask):
        return F.pad(action_tokens, (0, 34)), timestep, timestep, context, context_mask, None
    def post(self, x): return x[..., :14]


class Mot:
    num_layers = 30
    num_heads = 24
    def _build_expert_attention_io(self, expert, block, x, freqs, t_mod):
        return x*.2+block.index*.001, x*.3+block.index*.002, x*.5, x, t_mod, t_mod, t_mod, t_mod, False
    def _apply_expert_post_block_tensor(self, block, residual_x, mixed_attn_out, gate_msa,
                                      shift_mlp, scale_mlp, gate_mlp, context, context_mask):
        return residual_x+.01*mixed_attn_out


class Scheduler:
    def step(self, pred, delta, latents): return latents+delta*pred


def main():
    model = types.SimpleNamespace(action_expert=Expert(), mot=Mot(), infer_action_scheduler=Scheduler(), device='cpu')
    generator = torch.Generator().manual_seed(17)
    args = (torch.randn(1,32,14,generator=generator), torch.randn(1,2,48,generator=generator),
            torch.ones(1,2,dtype=torch.bool),
            [torch.randn(1,120,48,generator=generator) for _ in range(30)],
            [torch.randn(1,120,48,generator=generator) for _ in range(30)],
            torch.ones(32,152,dtype=torch.bool), torch.linspace(1000,100,10), torch.full((10,),-.1))
    runner = QualityRunner(model, schedules_path=AUDITS/'low97_rescue_20261112_v2/SCHEDULES.json')
    before = [args[0].clone(), *[x.clone() for x in args[3]], *[x.clone() for x in args[4]]]
    expected = {b: runner.references[b](*args) for b in (97,165)}
    for mode in ('pair', 'low', 'pair'):
        for capture in (False, True):
            runner.mode=mode;runner.capture_features=capture;runner(*args)
            assert torch.equal(runner.outputs[97],expected[97])
            if mode=='pair': assert torch.equal(runner.outputs[165],expected[165])
            assert runner.last['total_fresh_action_blocks']==(232 if mode=='pair' else 97)
            if capture:
                assert runner.features['world'].shape==(3,3,48)
                assert runner.features['prefix_hidden'].shape==(2,48)
                assert runner.features['hidden97'].shape==(2,48)
                if mode=='pair':assert runner.features['hidden165'].shape==(2,48)
            else: assert runner.features=={}
    assert all(torch.equal(a,b) for a,b in zip(before,[args[0],*args[3],*args[4]]))
    camera = torch.zeros(1,12,10,48)
    camera[:,:8]=1;camera[:,8:,:5]=2;camera[:,8:,5:]=3
    pooled=world_pool([camera.reshape(1,120,48)]*30)
    assert torch.equal(pooled,torch.tensor([1.,2.,3.])[None,:,None].expand(3,3,48))
    assert not torch.equal(expected[97],expected[165]),'Tiny example must distinguish the schedules'
    checks=dict(status='passed',real_frozen_ActionLoop_on_tiny_cpu_model=True,
        pair_rollback_exact97_and165=True,pooled_and_unpooled_outputs_exact=True,
        low_pair_repeated_calls_isolated=True,counts_low97_pair232=True,
        inputs_not_mutated=True,camera_pool_geometry_verified=True,
        real_model_GPU_gate_still_required=True)
    print(json.dumps(checks,indent=2))


if __name__=='__main__': main()
