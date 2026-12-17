import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import types
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from core import layout, weights, summarize, intervene, diagnostic
from analyze import variation, stability, candidates


def sdpa(q,k,v,num_heads,ctx_mask=None):
    b,n,d=q.shape
    split=lambda x:x.reshape(b,x.shape[1],num_heads,d//num_heads).transpose(1,2)
    return F.scaled_dot_product_attention(split(q),split(k),split(v),attn_mask=ctx_mask).transpose(1,2).reshape(b,n,d)


def test_uniform_attention_and_spatial_layout():
    grid=layout(2,4,2,'horizontal')
    assert grid['camera'].tolist()==[0,0,1,1,0,0,1,1]
    p=weights(torch.zeros(1,3,4),torch.zeros(1,11,4),2,torch.ones(3,11,dtype=torch.bool))
    d,m,n=summarize(p,grid)
    assert d.shape==(2,3,len(n))
    np.testing.assert_allclose(d[...,n.index('video_mass')],8/11,rtol=1e-6)
    np.testing.assert_allclose(d[...,n.index('action_mass')],3/11,rtol=1e-6)
    for name in ('joint_entropy','video_entropy'): np.testing.assert_allclose(d[...,n.index(name)],1,rtol=1e-6)
    for name in ('camera0_fraction','camera0_x','camera0_y'): np.testing.assert_allclose(d[...,n.index(name)],.5,rtol=1e-6)
    np.testing.assert_allclose(m,1/8)


def test_mask_and_fp32_attention_matches_independent_output():
    torch.manual_seed(1)
    q,k,v=torch.randn(1,3,8),torch.randn(1,11,8),torch.randn(1,11,8)
    mask=torch.ones(3,11,dtype=torch.bool); mask[:,:2]=False
    p=weights(q,k,2,mask)
    expected=(p@v.reshape(1,11,2,4).transpose(1,2)[0]).transpose(0,1).reshape(1,3,8)
    torch.testing.assert_close(sdpa(q,k,v,2,mask),expected)
    assert torch.count_nonzero(p[...,:2])==0
    with pytest.raises(ValueError): weights(q,k,2,torch.zeros_like(mask))


def test_intervention_removes_video_only_for_selected_head():
    q=torch.zeros(1,2,4); k=torch.zeros(1,6,4)
    v=torch.zeros_like(k); v[:,:4]=9; v[:,4:]=3
    mask=torch.ones(2,6,dtype=torch.bool)
    base=sdpa(q,k,v,2,mask)
    got=intervene(sdpa,q,k,v,2,mask,[1],np.arange(4)).reshape(1,2,2,2)
    assert torch.equal(got[:,:,0],base.reshape(1,2,2,2)[:,:,0])
    torch.testing.assert_close(got[:,:,1],torch.full((1,2,2),3.))
    sham=intervene(sdpa,q,k,v,2,mask,[1],np.array([],dtype=np.int64))
    torch.testing.assert_close(sham,base)


def test_camera_mask_and_seam_validation():
    grid=layout(4,2,2,'vertical')
    assert grid['camera'].tolist()==[0,0,0,0,1,1,1,1]
    with pytest.raises(ValueError): layout(2,5,2,'horizontal')


def test_layer_effect_is_not_head_specialization():
    x=np.zeros((10,3,4,1)); x[:,1]=1; x[:,2]=2
    r=variation(x)
    assert r['inter_within_layer']==[0.] and r['intra_over_inter']==[None]
    assert r['inter_all_layer_heads'][0]>0


def test_stability_gate_requires_validation():
    names=['video_mass','camera0_fraction','video_entropy']
    states=[dict(key=['suite',t,e,0],phase='discovery' if e==0 else 'validation') for t in range(3) for e in range(3)]
    x=np.broadcast_to(np.linspace(.05,.95,8)[None,None,None,:,None],(9,10,2,8,3)).copy()
    r=candidates(x,states,names)
    assert len(r['selected'])==2 and all(c['validation_gate'] for c in r['considered'])
    for i,s in enumerate(states):
        if s['phase']=='validation': x[i]=x[i,:,:,::-1]
    assert not candidates(x,states,names)['selected']


def test_constant_head_ranks_are_undefined():
    names=['video_mass','camera0_fraction','video_entropy']
    states=[dict(key=['suite',t,e,0]) for t in range(2) for e in range(2)]
    x=np.ones((4,10,2,3,3))
    r=stability(x,states,names)
    assert r['task']['rank_stability']['video_mass']['median'] is None


def fake_model(monkeypatch):
    module=types.ModuleType('audit_fake_mot'); module.flash_attention=sdpa
    monkeypatch.setitem(sys.modules,'audit_fake_mot',module)
    class Mot:
        num_layers=2; num_heads=2; attn_head_dim=2
    Mot.__module__='audit_fake_mot'
    class Video:
        def prepare(self): return (torch.zeros(1,8,4),None,None,None,None,None,1,2,4,8)
    class Model:
        mot=Mot(); video_expert=Video()
        def _denoise_action_with_video_cache(self,*,timestep_action):
            x=torch.ones(1,32,4)
            for _ in range(self.mot.num_layers):
                x=module.flash_attention(q=x,k=torch.ones(1,40,4),v=torch.ones(1,40,4),num_heads=2,ctx_mask=torch.ones(32,40,dtype=torch.bool))
            return x
    return Model(),module


def test_observer_output_identity_and_restoration(monkeypatch):
    model,module=fake_model(monkeypatch)
    baseline=model._denoise_action_with_video_cache(timestep_action=torch.tensor([1000.]))
    with diagnostic(model,dict(cameras=2,orientation='horizontal')) as record:
        model.video_expert.prepare()
        for t in range(10):
            actual=model._denoise_action_with_video_cache(timestep_action=torch.tensor([float(t)]))
            assert torch.equal(actual,baseline)
    assert record['calls']==20 and len(record['descriptors'])==20
    assert module.flash_attention is sdpa
    assert '_denoise_action_with_video_cache' not in model.__dict__
    assert 'prepare' not in model.video_expert.__dict__


def test_observer_restores_on_exception(monkeypatch):
    model,module=fake_model(monkeypatch)
    with pytest.raises(RuntimeError):
        with diagnostic(model,dict(cameras=2,orientation='horizontal')):
            raise RuntimeError('simulated failure')
    assert module.flash_attention is sdpa
    assert '_denoise_action_with_video_cache' not in model.__dict__
