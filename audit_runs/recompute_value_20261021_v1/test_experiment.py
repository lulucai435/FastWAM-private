import sys,types,unittest
from unittest.mock import patch
import numpy as np
import torch
from features import SITES,LAYERS,STEPS,prepare_world,probe,oracle_metrics
from predictors import fit_one,predict,indices,shuffled_world,metrics,Policy
from value_runtime import ValueLoop


class PredictorTests(unittest.TestCase):
    def test_empty_job_lookup_fails_closed_on_unknown_output(self):
        from submit import parse_list
        self.assertEqual(parse_list('No jobs found\n'),[])
        self.assertEqual(parse_list('[]'),[])
        with self.assertRaises(ValueError):parse_list('network error')
        with self.assertRaises(ValueError):parse_list('{}')

    def rows(self):
        return [dict(A=[float(i%2),1.],B=[float(i)],C=[float(i+100)],oracle=[1.,2.,3.,4.],
            layer=4,step=3,age=1,state_id=i,rmse=.01*(i+1)) for i in range(8)]

    def test_feature_permissions(self):
        r=self.rows()[0]
        self.assertEqual(indices(r,'A'),[0,1]);self.assertEqual(indices(r,'B'),[0,1,2])
        self.assertEqual(indices(r,'C'),[0,1,2,3]);self.assertEqual(indices(r,'oracle_strong'),[0,1,4,5,6,7])
        with self.assertRaises(AssertionError):Policy('oracle_cosine',[],self.rows())

    def test_shuffle_preserves_controls_and_changes_world(self):
        from predictors import matrix
        r=self.rows();x=matrix(r);y=shuffled_world(x,r,1)
        np.testing.assert_equal(x[:,:3],y[:,:3]);np.testing.assert_equal(x[:,4:],y[:,4:])
        self.assertTrue(np.all(x[:,3]!=y[:,3]));self.assertEqual(set(x[:,3]),set(y[:,3]))

    def test_serialized_predictor_and_equal_width(self):
        import json
        rng=np.random.default_rng(1);x=rng.normal(size=(80,8));y=x[:,0]*.2+x[:,1]
        for ids in ([0,1],list(range(8))):
            m=fit_one(x,y,ids,.01,17);self.assertEqual(len(m['coef']),65)
            np.testing.assert_allclose(predict([m],x),predict([json.loads(json.dumps(m))],x))
            changed=x.copy();changed[:,7]+=500
            if 7 not in ids:np.testing.assert_equal(predict([m],x),predict([m],changed))

    def test_counterfactual_grid(self):
        self.assertEqual(len(SITES),48)
        self.assertTrue(all(0<=t-age<t for l,t,age in SITES))

    def test_masked_probe(self):
        k=torch.randn(1,5,24);v=torch.randn_like(k);mask=torch.zeros(3,8,dtype=torch.bool)
        world=prepare_world([k],[v],mask)[0]
        p,y,s=probe(torch.randn(1,3,24),world)
        self.assertTrue(torch.isfinite(y).all());self.assertEqual(float(p.sum()),0.)

    def test_bf16_reconstruction_control_is_needed(self):
        before=torch.tensor([1.],dtype=torch.bfloat16);after=torch.tensor([.001],dtype=torch.bfloat16)
        self.assertFalse(torch.equal(before+(after-before),after))


def fake_model():
    class Expert:
        blocks=[types.SimpleNamespace(norm1=lambda x:x,self_attn=types.SimpleNamespace(
            q=lambda x:x,norm_q=lambda x:x),num_heads=24) for _ in range(30)]
        def prepare(self,action_tokens,timestep,context,context_mask):
            return action_tokens,None,timestep,context,context_mask,None
        def post(self,x):return .1*x
    class Mot:
        num_heads=24
        def _split_modulation(self,b,tm):return (tm*.01,tm*0,tm*0,tm*0,tm*0,tm*0)
        def _build_expert_attention_io(self,expert,block,x,freqs,t_mod):
            q=x+t_mod*.01
            return q,q,x,x,None,None,None,None,False
        def _apply_expert_post_block_tensor(self,**kw):
            x=kw['residual_x'];return x+torch.tanh(kw['mixed_attn_out'])*.01
    return types.SimpleNamespace(action_expert=Expert(),mot=Mot(),
        infer_action_scheduler=types.SimpleNamespace(step=lambda pred,delta,x:x+pred*delta))


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1);torch.set_num_threads(1)
        def attention(q,k,v,num_heads,ctx_mask):
            def h(x):return x.reshape(1,x.shape[1],24,1).transpose(1,2)
            z=(h(q)@h(k).transpose(-1,-2)).masked_fill(~ctx_mask,-torch.inf)
            return (z.softmax(-1)@h(v)).transpose(1,2).flatten(2)
        mot=types.ModuleType('fastwam.models.wan22.mot');mot.flash_attention=attention
        dit=types.ModuleType('fastwam.models.wan22.wan_video_dit')
        dit.modulate=lambda x,shift,scale:x*(1+scale)+shift
        dit.rope_apply=lambda q,freqs,heads:q
        self.modules=patch.dict(sys.modules,{'fastwam.models.wan22.mot':mot,
            'fastwam.models.wan22.wan_video_dit':dit});self.modules.start()
        self.model=fake_model();self.args=(torch.randn(1,3,24),None,None,
            [torch.randn(1,5,24) for _ in range(30)],
            [torch.randn(1,5,24) for _ in range(30)],torch.ones(3,8,dtype=torch.bool),
            torch.linspace(1,0,10),torch.ones(10)*-.1)
    def tearDown(self):self.modules.stop()

    def test_trace_exact_and_anchor_choice(self):
        plain=ValueLoop(self.model)(*self.args);traced=ValueLoop(self.model,collect=True)(*self.args)
        self.assertTrue(torch.equal(plain,traced))
        a=ValueLoop(self.model,intervention=(4,6,5))(*self.args)
        b=ValueLoop(self.model,intervention=(4,6,2))(*self.args)
        self.assertFalse(torch.equal(a,b));self.assertTrue(torch.equal(plain,ValueLoop(self.model)(*self.args)))

    def test_sequential_budget_reset_and_no_future_features(self):
        for score in (-1.,1.):
            policy=types.SimpleNamespace(score=lambda a,b,c:score,threshold={3:0,6:0,9:0})
            loop=ValueLoop(self.model,policy=policy)
            a=loop(*self.args);b=loop(*self.args)
            self.assertTrue(torch.equal(a,b));self.assertEqual(sum(d['skip'] for d in loop.decisions),9)
            for t in STEPS:self.assertEqual(sum(d['skip'] for d in loop.decisions if d['step']==t),3)


if __name__=='__main__':unittest.main()
