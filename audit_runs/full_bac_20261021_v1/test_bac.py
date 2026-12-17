import ast
import itertools
from pathlib import Path
import sys
import types
import unittest
import numpy as np
import torch
from bac_schedule import optimal_updates,bubbling_union,schedule
from bac_runtime import BACLoop

ROOT=Path(__file__).resolve().parent


class ScheduleTests(unittest.TestCase):
    def test_official_dp_parity(self):
        path=ROOT/'official_reference/BACInfer/analysis/optimal_cache_scheduler.py'
        tree=ast.parse(path.read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
        fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='compute_optimal_steps')
        fn.returns=None
        namespace={'np':np,'logger':__import__('logging').getLogger('test')}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(path),'exec'),namespace)
        rng=np.random.RandomState(42)
        for n in (3,5,10):
            for sim in [np.ones((n,n)),rng.uniform(-1,1,(n,n)),np.eye(n)]:
                for m in range(1,n+1):
                    obj=types.SimpleNamespace(similarity_matrix=sim,metric='cosine')
                    self.assertEqual(optimal_updates(sim,m),namespace['compute_optimal_steps'](obj,m))

    def test_dp_bruteforce(self):
        sim=np.random.RandomState(17).uniform(-1,1,(7,7))
        def score(steps):return sum(sim[a,a:b].sum() for a,b in zip(steps,list(steps[1:])+[7]))
        for m in range(1,8):
            best=max(score((0,)+c) for c in itertools.combinations(range(1,7),m-1))
            self.assertAlmostEqual(score(optimal_updates(sim,m)),best)

    def test_bua_all_downstream_and_no_mutation(self):
        a=np.zeros((10,12),bool);a[0]=True
        a[2,2]=True;a[4,5]=True;a[7,11]=True
        saved=a.copy();err=np.arange(12,dtype=float);err[0]=100;err[4]=99
        out,selected=bubbling_union(a,err,2)
        self.assertEqual(selected,[0,4])
        self.assertEqual(np.flatnonzero(out[:,0]).tolist(),[0,2,4,7])
        self.assertEqual(np.flatnonzero(out[:,4]).tolist(),[0,4,7])
        self.assertTrue(np.array_equal(a,saved))

    def test_bua_official_forward_order_equivalence(self):
        rng=np.random.RandomState(31)
        for _ in range(50):
            a=rng.rand(10,90)>.6;a[0]=True;errors=rng.rand(90)
            actual,selected=bubbling_union(a,errors,5)
            expected=a.copy()
            # Official implementation includes FFN layers >= selected layer.
            for b in selected:
                indices=list(range((b//3)*3+2,90,3))
                expected[:,b]|=expected[:,indices].any(axis=1)
            self.assertTrue(np.array_equal(actual,expected))

    def test_counts_and_initial_refresh(self):
        sim=np.tile(np.eye(10)[None],(90,1,1));err=np.arange(90.)
        for count in (3,5,7):
            result=schedule(sim,err,count,0)
            self.assertEqual(result['skipped_submodule_calls'],90*(10-count))
            self.assertFalse(np.array(result['mask'])[0].any())


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.calls=np.zeros((30,3),int)
        modules=['fastwam','fastwam.models','fastwam.models.wan22','fastwam.models.wan22.mot']
        self.saved={n:sys.modules.get(n) for n in modules}
        for n in modules:sys.modules[n]=types.ModuleType(n)
        motmodule=sys.modules[modules[-1]]
        motmodule.flash_attention=lambda q,k,v,**kw:q*.01+v.mean(dim=1,keepdim=True)*.02
        motmodule.modulate=lambda x,shift,scale:x*(1+scale)+shift
        class Block:
            def __init__(inner,l):
                inner.norm2=lambda x:x*.1;inner.norm3=lambda x:x*.2
                inner.self_attn=types.SimpleNamespace(o=lambda x:x*.3)
                def cross(x,ctx,**kw):self.calls[l,1]+=1;return x*.01+ctx*.001
                def ffn(x):self.calls[l,2]+=1;return x*.01
                inner.cross_attn=cross;inner.ffn=ffn
        class Mot:
            num_heads=1
            def _split_modulation(inner,block,t):
                return t*.01,t*.02,t*.03+1,t*.04,t*.05,t*.06+1
            def _build_expert_attention_io(inner,expert,block,x,freqs,t_mod):
                l=expert.blocks.index(block);self.calls[l,0]+=1
                _,_,g,shift,scale,mg=inner._split_modulation(block,t_mod)
                return x,x,x,x,g,shift,scale,mg,False
        expert=types.SimpleNamespace(blocks=[Block(l) for l in range(30)],post=lambda x:x)
        expert.prepare=lambda action_tokens,timestep,context,context_mask:(action_tokens,None,timestep,context,context_mask,None)
        self.model=types.SimpleNamespace(mot=Mot(),action_expert=expert,device='cpu',
            infer_action_scheduler=types.SimpleNamespace(step=lambda pred,delta,latents:latents-pred*delta))
        x=torch.ones(1,2,3)*.3;ctx=torch.ones_like(x)*.4
        self.args=(x,ctx,torch.ones(1,2),[x*.1 for _ in range(30)],
            [x*.2 for _ in range(30)],torch.ones(2,4),torch.arange(10.)*.1,torch.ones(10)*.01)

    def tearDown(self):
        for n,v in self.saved.items():
            if v is None:sys.modules.pop(n,None)
            else:sys.modules[n]=v

    def reference(self,args,mask):
        x,ctx,cm,vk,vv,attn,ts,ds=args;cache={}
        for t,delta in enumerate(ds):
            y=x
            for l in range(30):
                _,_,g,shift,scale,mg=self.model.mot._split_modulation(None,ts[t])
                values=[None]*3
                for kind in range(3):
                    b=3*l+kind
                    if mask[t,b]:v=cache[b]
                    elif kind==0:v=g*(y*.01+torch.cat([vv[l],y],1).mean(1,keepdim=True)*.02)*.3
                    elif kind==1:v=y*.2*.01+ctx*.001
                    else:v=mg*((y*.1)*(1+scale)+shift)*.01
                    cache[b]=v;y=y+v
            x=x-y*delta
        return x

    def test_fresh_runtime(self):
        actual=BACLoop(self.model)(*self.args)
        self.assertTrue(torch.allclose(actual,self.reference(self.args,np.zeros((10,90),bool)),atol=1e-7,rtol=1e-6))
        self.assertTrue(np.array_equal(self.calls,np.full((30,3),10)))

    def test_partial_cache_counts_and_reset(self):
        mask=np.random.RandomState(9).rand(10,90)>.5;mask[0]=False
        loop=BACLoop(self.model,mask)
        actual=loop(*self.args)
        self.assertTrue(torch.allclose(actual,self.reference(self.args,mask),atol=1e-7,rtol=1e-6))
        self.assertTrue(np.array_equal(self.calls,(~mask).sum(0).reshape(30,3)))
        changed=list(self.args);changed[0]=-changed[0];changed[1]=changed[1]*2
        self.assertTrue(torch.allclose(loop(*changed),self.reference(changed,mask),atol=1e-7,rtol=1e-6))
        self.assertTrue(torch.equal(loop(*self.args),actual))

    def test_first_step_must_refresh(self):
        with self.assertRaises(AssertionError):BACLoop(self.model,np.ones((10,90),bool))


if __name__=='__main__':unittest.main(verbosity=2)
