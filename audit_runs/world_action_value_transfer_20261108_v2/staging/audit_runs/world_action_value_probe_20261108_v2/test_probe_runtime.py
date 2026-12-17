import sys, types, unittest
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "action_residual_acs_20261019_v1"
sys.path.insert(0, str(BASE))
import probe_runtime as probe
import runtime

def cpu_flash(q, k, v, num_heads, ctx_mask):
    shape=q.shape
    split=lambda a:a.reshape(a.shape[0],a.shape[1],num_heads,-1).transpose(1,2)
    return F.scaled_dot_product_attention(split(q),split(k),split(v),attn_mask=ctx_mask).transpose(1,2).reshape(shape)

def fixture(record=False):
    builds=[]
    class Block(torch.nn.Module):
        def __init__(self,i):
            super().__init__(); self.index=i; self.self_attn=torch.nn.Module()
            self.self_attn.o=torch.nn.Linear(28,14,bias=True,dtype=torch.bfloat16)
            with torch.no_grad():
                self.self_attn.o.weight.copy_(torch.cat((torch.eye(14,dtype=torch.bfloat16)*.4,torch.eye(14,dtype=torch.bfloat16)*.2),1))
                self.self_attn.o.bias.fill_(.15)
    class Expert:
        def __init__(self): self.blocks=torch.nn.ModuleList([Block(i) for i in range(30)])
        def prepare(self,action_tokens,timestep,context,context_mask): return action_tokens,timestep,timestep,context,context_mask,context
        def post(self,x): return x*.05
    class Mot:
        num_layers,num_heads=30,2
        def _build_expert_attention_io(self,x,block,t_mod,**kwargs):
            if record: builds.append(block.index)
            wide=torch.cat((x,x*.5),-1); q=wide+t_mod.reshape(1,1,1)*.0001; k,v=wide*.5,wide*.7+block.index*.001
            gate=torch.ones((1,1,14),dtype=x.dtype)*(t_mod.reshape(1,1,1)*.00002)
            return q,k,v,x,gate,x,x,x,False
        def _apply_expert_post_block_tensor(self,block,residual_x,mixed_attn_out,gate_msa,**kwargs): return residual_x+gate_msa*block.self_attn.o(mixed_attn_out)
    class Scheduler:
        def step(self,pred,delta,latents): return latents-pred*delta
    model=types.SimpleNamespace(action_expert=Expert(),mot=Mot(),infer_action_scheduler=Scheduler(),device=torch.device('cpu'))
    lat=torch.linspace(-1,1,448).reshape(1,32,14).to(torch.bfloat16); ctx=torch.zeros(1,2,14,dtype=torch.bfloat16)
    vk=[torch.linspace(-.7,.8,140).reshape(1,5,28).to(torch.bfloat16)+i*.002 for i in range(30)]; vv=[x*.9+.1 for x in vk]
    mask=torch.ones(32,37,dtype=torch.bool); mask[::2,5::3]=False
    args=(lat,ctx,torch.ones(1,2,dtype=torch.bool),vk,vv,mask,torch.linspace(1000,100,10).to(torch.bfloat16),torch.full((10,),.1,dtype=torch.bfloat16))
    return model,args,builds

class RuntimeTests(unittest.TestCase):
    def flash(self):
        m=types.ModuleType('fastwam.models.wan22.mot'); m.flash_attention=cpu_flash
        return patch.dict(sys.modules,{m.__name__:m})
    def test_fixed_prefix_and_suffix_count(self):
        model,args,builds=fixture(True)
        with self.flash(),torch.no_grad():
            seg=probe.InteractionSegments(model)
            out=seg.main_prefix(*args)
            frozen=probe._base.Segments(model,compiled=False).prefix(*args)
            self.assertEqual(len(out),8); self.assertEqual(builds[:33],list(range(30))+[0,1,2])
            for a,b in zip(out[:7],frozen[:7]):
                if isinstance(a,tuple): self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,b)))
                else: self.assertTrue(torch.equal(a,b))
            # 33 fresh layer evaluations (30 at step zero, then 3 at step one).
            self.assertEqual(len(builds[:33]),33)
            mask=[[False]*30 for _ in range(10)]
            suffix=seg.suffix(mask)
            got=suffix(out[:7],*args[1:])
            fixed=runtime.ActionLoop(model,mask=mask)(*args)
            self.assertTrue(torch.equal(got,fixed))
    def test_payload_and_two_probe_calls_are_pure(self):
        model,args,_=fixture()
        with self.flash(),torch.no_grad():
            seg=probe.InteractionSegments(model)
            state=seg.main_prefix(*args); p=state[-1]
            self.assertEqual(len(p),11); snapshot=tuple(x.clone() for x in p)
            a=seg.probe_features(p); b=seg.probe_features(p)
            self.assertTrue(torch.equal(a,b)); self.assertEqual(a.shape,(18,)); self.assertTrue(torch.isfinite(a).all())
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(p,snapshot)))
            self.assertEqual(p[0].shape[1],8); self.assertEqual(p[1].shape[1],32); self.assertEqual(p[2].shape[1],32)
            self.assertEqual(p[4].shape[1],8); self.assertEqual(p[5].shape[1],32)
    def test_action_mask_broadcast_shapes_keep_all_keys(self):
        for shape in ((32,37),(1,1,32,37)):
            model,args,_=fixture(); args=list(args); args[5]=args[5].reshape(shape)
            with self.flash(),torch.no_grad():
                seg=probe.InteractionSegments(model); payload=seg.main_prefix(*args)[-1]
                self.assertEqual(payload[-1].shape[-2:],(8,32)); self.assertEqual(payload[1].shape[1],32)
                self.assertEqual(seg.probe_features(payload).shape,(18,))
    def test_rectangular_projection_and_isolated_fullgraph_a_b_a(self):
        i0=torch.ones(1,8,28); i1=i0*3; w=torch.cat((torch.eye(14),torch.eye(14)),1)
        f=probe.interaction_features(i0,i1,torch.full((1,1,14),.5),torch.full((1,8,14),4.),w)
        torch.testing.assert_close(f,torch.tensor([2.,4.]+[2.]*8+[4.]*8),rtol=0,atol=0)
        model,args,_=fixture()
        with self.flash(),torch.no_grad():
            seg=probe.InteractionSegments(model)
            main=torch.compile(seg.main_prefix,backend='eager',fullgraph=True)
            probe_fn=torch.compile(seg.probe_features,backend='eager',fullgraph=True)
            a=main(*args); fa=probe_fn(a[-1]); b=main(args[0]+.25,*args[1:]); fb=probe_fn(b[-1]); aa=main(*args); faa=probe_fn(aa[-1])
            self.assertTrue(torch.equal(fa,faa)); self.assertFalse(torch.equal(fa,fb))

if __name__=='__main__': unittest.main()
