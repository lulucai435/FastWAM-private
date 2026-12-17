import math
import unittest
import torch
import torch.nn.functional as F
from ab_select import (HeadKVSelector, QueryPrototypeCollector, _heads, _flat,
                       a_diversity, b_prototype, load_prototypes,save_prototypes)

class TestAB(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.b, self.h, self.d, self.sv, self.sa = 2, 3, 8, 10, 4
        B,H,D,Sv,Sa = self.b,self.h,self.d,self.sv,self.sa
        self.kv=[torch.randn(B,Sv,H*D)]
        self.vv=[torch.randn(B,Sv,H*D)]
        self.qa=torch.randn(B,Sa,H*D)
        self.ka=torch.randn(B,Sa,H*D)
        self.va=torch.randn(B,Sa,H*D)
        self.mask=torch.ones(Sa,Sv+Sa,dtype=torch.bool)

    def test_full_equals_eager_sdpa(self):
        x=HeadKVSelector(mode='full',keep=self.sv,num_heads=self.h)
        x.prepare(self.kv,self.vv)
        o=x.attend(0,self.qa,self.ka,self.va,self.kv[0],self.vv[0],self.mask)
        q=_heads(self.qa,self.h)
        k=torch.cat([_heads(self.kv[0],self.h),_heads(self.ka,self.h)],dim=-2)
        v=torch.cat([_heads(self.vv[0],self.h),_heads(self.va,self.h)],dim=-2)
        ref=_flat(F.scaled_dot_product_attention(q,k,v,attn_mask=self.mask))
        self.assertTrue(torch.allclose(o,ref,atol=1e-6,rtol=1e-6))

    def test_exact_masking_semantics(self):
        # Logical compact K/V attention matches keeping selected keys under dense mask.
        x=HeadKVSelector(mode='A',keep=5,num_heads=self.h)
        idx=x.prepare(self.kv,self.vv)[0]
        sparse=x.attend(0,self.qa,self.ka,self.va,self.kv[0],self.vv[0],self.mask)
        q=_heads(self.qa,self.h)
        k=torch.cat([_heads(self.kv[0],self.h),_heads(self.ka,self.h)],dim=-2)
        v=torch.cat([_heads(self.vv[0],self.h),_heads(self.va,self.h)],dim=-2)
        fullmask=torch.ones(self.b,self.h,self.sa,self.sv+self.sa,dtype=torch.bool)
        fullmask[...,:self.sv]=False
        fullmask[...,:self.sv].scatter_(-1,idx[:,:,None,:].expand(-1,-1,self.sa,-1),True)
        oracle=_flat(F.scaled_dot_product_attention(q,k,v,attn_mask=fullmask))
        self.assertTrue(torch.allclose(sparse,oracle,atol=1e-6,rtol=1e-6))

    def test_original_mask_is_preserved(self):
        self.mask[:,:3]=False
        x=HeadKVSelector(mode='A_shared',keep=5,num_heads=self.h)
        idx=x.prepare(self.kv,self.vv)[0]
        sparse=x.attend(0,self.qa,self.ka,self.va,self.kv[0],self.vv[0],self.mask)
        q=_heads(self.qa,self.h)
        k=torch.cat([_heads(self.kv[0],self.h),_heads(self.ka,self.h)],dim=-2)
        v=torch.cat([_heads(self.vv[0],self.h),_heads(self.va,self.h)],dim=-2)
        densemask=self.mask[None,None].expand(self.b,self.h,-1,-1).clone()
        densemask[...,:self.sv]=False
        densemask[...,:self.sv].scatter_(-1,idx[:,:,None,:].expand(-1,-1,self.sa,-1),True)
        densemask &= self.mask
        oracle=_flat(F.scaled_dot_product_attention(q,k,v,attn_mask=densemask))
        self.assertTrue(torch.allclose(sparse,oracle,atol=1e-6,rtol=1e-6))

    def test_a_b_shape_shared_and_unique(self):
        p=torch.randn(self.h,4,self.d)
        for mode in ['A','A_shared','B','B_shared','random']:
            x=HeadKVSelector(mode=mode,keep=5,num_heads=self.h,prototypes=p.unsqueeze(0))
            idx=x.prepare(self.kv,self.vv)[0]
            self.assertEqual(tuple(idx.shape),(self.b,self.h,5))
            self.assertTrue(((idx>=0)&(idx<self.sv)).all())
            self.assertTrue((idx.diff(dim=-1)>0).all())
            if mode.endswith('shared'):
                self.assertTrue((idx[:,0]==idx[:,1]).all())

    def test_collector_and_prototypes(self):
        c=QueryPrototypeCollector(num_layers=1,heads=self.h,max_samples=30,samples_per_call=3)
        for i in range(20): c.add(0,torch.randn(self.b,self.sa,self.h*self.d))
        p=c.fit(4,iterations=3)
        self.assertEqual(tuple(p.shape),(1,self.h,4,self.d))
        with torch.no_grad():
            idx=b_prototype(self.kv[0],p[0],self.h,keep=5)
        self.assertEqual(tuple(idx.shape),(self.b,self.h,5))
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as t:
            path=Path(t)/'p.pt';save_prototypes(path,p,c)
            loaded,md=load_prototypes(path)
            self.assertTrue(torch.equal(loaded,p))
            self.assertEqual(md['query_space'],'post_norm_post_rope')

    def test_pruning_exact_duplicate_changes_softmax_mass(self):
        # Even exact duplicate video KV doesn't guarantee unchanged mixed attention.
        q=torch.tensor([[[[1.,0.]]]])
        k=torch.tensor([[[[1.,0.],[1.,0.],[0.,1.]]]])
        v=torch.tensor([[[[1.,0.],[1.,0.],[0.,1.]]]])
        original=F.scaled_dot_product_attention(q,k,v)
        removed=F.scaled_dot_product_attention(q,k[:,:,1:],v[:,:,1:])
        self.assertGreater((original-removed).abs().max().item(),1e-3)

if __name__=='__main__': unittest.main(verbosity=2)

# BF16 smoke validation with real LIBERO dimensions (CPU execution, synthetic values).
# Kept outside unittest to avoid slowing ordinary unit tests; run with:
#   python -c 'from test_ab_select import smoke_libero_bf16; smoke_libero_bf16()'
def smoke_libero_bf16():
    torch.manual_seed(3407)
    b,h,d,sv,sa=1,24,128,98,32
    k=torch.randn(b,sv,h*d,dtype=torch.bfloat16)
    v=torch.randn_like(k)
    q=torch.randn(b,sa,h*d,dtype=torch.bfloat16)
    ka=torch.randn_like(q);va=torch.randn_like(q)
    p=torch.randn(1,h,4,d)
    for mode in ('A','A_shared','B','B_shared'):
        s=HeadKVSelector(mode=mode,keep=49,num_heads=h,prototypes=p)
        ix=s.prepare([k],[v])[0]
        y=s.attend(0,q,ka,va,k,v,torch.ones(sa,sv+sa,dtype=torch.bool))
        assert ix.shape==(b,h,49) and y.shape==(b,sa,h*d)
        assert y.isfinite().all() and y.dtype==torch.bfloat16
    print('LIBERO-size BF16 synthetic smoke passed (4 selector modes)')
