"""CPU tests for v2 math, masks, source projection and deterministic selection."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import math
import hashlib
import numpy as np
import torch
from observer import explicit_diagnostic,FIELDS,MATRIX_FIELDS,VALID_FIELDS,observe,bf16_bits
from independent_review import replay_one
from analyze import matrix_comparison


def fixture():
 torch.manual_seed(7)
 q=torch.zeros((1,32,3072),dtype=torch.bfloat16)
 k=torch.zeros((1,130,3072),dtype=torch.bfloat16)
 v=torch.randn((1,130,3072),dtype=torch.bfloat16)*.01
 mask=torch.ones((32,130),dtype=torch.bool)
 w=torch.randn((1024,3072),dtype=torch.bfloat16)*.001
 b=torch.randn(1024,dtype=torch.bfloat16)*.001
 yy,xx=np.meshgrid(np.arange(7),np.arange(14),indexing='ij')
 grid=dict(height=7,width=14,cameras=2,camera=(xx>=7).ravel(),x=((xx%7+.5)/7).ravel(),y=((yy+.5)/7).ravel())
 return q,k,v,mask,w,b,grid


def test_uniform_mass_and_action_geometry():
 q,k,v,mask,w,b,grid=fixture()
 z=explicit_diagnostic(q,k,v,24,mask,w,b,grid)
 cols={name:i for i,name in enumerate(FIELDS)}
 p=z['p'];t=z['query']
 torch.testing.assert_close(p.sum(-1),torch.ones((24,32)),atol=1e-6,rtol=0)
 torch.testing.assert_close(t[...,cols['video_mass']],torch.full((24,32),98/130),atol=1e-6,rtol=0)
 torch.testing.assert_close(t[...,cols['action_mass']],torch.full((24,32),32/130),atol=1e-6,rtol=0)
 torch.testing.assert_close(t[...,cols['self']],torch.full((24,32),1/32),atol=1e-6,rtol=0)
 assert math.isclose(t[0,0,cols['near']].item(),2/32,abs_tol=1e-6)
 assert math.isclose(t[0,16,cols['near']].item(),4/32,abs_tol=1e-6)
 assert math.isclose(t[0,0,cols['earlier']].item(),0,abs_tol=1e-6)
 assert math.isclose(t[0,31,cols['later']].item(),0,abs_tol=1e-6)
 assert z['visible'].shape==(24,32,2) and z['visible'][0,0].tolist()==[98,32]
 assert z['incoming_index'][0].item()==0
 assert torch.isfinite(t).all() and max(z['gates'].values())<1e-4


def test_masks_and_invalid_conditionals_are_missing():
 q,k,v,mask,w,b,grid=fixture()
 mask[0,98:]=False;mask[1,:98]=False
 mask[2,98:129]=False
 z=explicit_diagnostic(q,k,v,24,mask,w,b,grid)
 c={name:i for i,name in enumerate(FIELDS)}
 assert z['visible'][0,0].tolist()==[98,0]
 assert torch.isnan(z['query'][0,0,c['self']])
 assert torch.isnan(z['query'][0,1,c['video_entropy']])
 assert z['query'][0,2,c['action_entropy']].item()==0
 assert z['valid'][0,0,VALID_FIELDS.index('action')].item() is False
 assert z['valid'][0,1,VALID_FIELDS.index('video')].item() is False
 assert z['gates']['masked_max']==0


def test_shared_action_column_and_bias_once():
 q,k,v,mask,w,b,grid=fixture()
 # Head0 (first 128 channels), all queries favor action key7.
 q[0,:,0]=20;k[0,98+7,0]=20
 z=explicit_diagnostic(q,k,v,24,mask,w,b,grid)
 cols={name:i for i,name in enumerate(FIELDS)}
 assert z['incoming_index'][0].item()==7
 assert z['matrix'][0,MATRIX_FIELDS.index('incoming_top1_mass')].item()>.99
 assert z['query'][0,:,cols['action_mass']].min().item()>.99
 assert z['gates']['projection_decomposition_max']<1e-4


def test_source_vectors_are_not_mass_shares():
 q,k,v,mask,w,b,grid=fixture()
 # Put all video values at 0, action values nonzero. Uniform P retains video mass.
 v[:,:98]=0
 z=explicit_diagnostic(q,k,v,24,mask,w,b,grid)
 cols={name:i for i,name in enumerate(FIELDS)}
 assert z['query'][0,0,cols['video_mass']].item()>.7
 assert z['query'][0,0,cols['projected_video_norm_share']].item()==0
 assert z['query'][0,0,cols['cancellation_ratio']].item()>0


def test_independent_fp64_replay_from_saved_qkv(tmp_path):
 q,k,v,mask,w,b,grid=fixture()
 z=explicit_diagnostic(q,k,v,24,mask,w,b,grid)
 (tmp_path/'verification_tensors').mkdir();(tmp_path/'per_state_descriptors').mkdir()
 np.savez_compressed(tmp_path/'per_state_descriptors/state0000.npz',
  p=z['p'][0].detach().numpy()[None,None,None],
  query=z['query'][0].detach().numpy()[None,None,None],
  valid=z['valid'][0].detach().numpy()[None,None,None],
  visible=z['visible'][0].detach().numpy()[None,None,None])
 path=tmp_path/'verification_tensors/s.npz'
 np.savez_compressed(path,q=q[0,:,:128].float().numpy(),k=k[0,:,:128].float().numpy(),
  v=v[0,:,:128].float().numpy(),mask=mask.numpy(),o_weight=w[:,:128].float().numpy(),
  o_bias=b.float().numpy(),sdpa=z['yfull'][0].to(torch.bfloat16).float().detach().numpy(),
  q_bf16_bits=bf16_bits(q[0,:,:128]),k_bf16_bits=bf16_bits(k[0,:,:128]),
  v_bf16_bits=bf16_bits(v[0,:,:128]),o_weight_bf16_bits=bf16_bits(w[:,:128]),
  o_bias_bf16_bits=bf16_bits(b),sdpa_bf16_bits=bf16_bits(z['yfull'][0].to(torch.bfloat16)),
  video_token_indices=np.arange(98,dtype=np.int16),action_token_indices=np.arange(98,130,dtype=np.int16),
  camera_token_ids=grid['camera'],head_layout='b s (n d) -> b n s d; output weight [1024,24,128]',
  dtype='torch.bfloat16',scale=1/(128**.5),step=0,layer=0,head=0)
 row=replay_one(tmp_path,dict(file='verification_tensors/s.npz',
  sha256=hashlib.sha256(path.read_bytes()).hexdigest(),state_id=0),{})
 assert row['max_probability_error']<1e-6 and row['max_descriptor_error']<1e-5


def test_matrix_comparison_retains_query_structure():
 p=np.full((10,32,130),1/130,dtype=np.float32)
 a=matrix_comparison(p,p)
 assert a['video']['mean_js']['mean']==0 and a['action']['mean_js']['mean']==0
 other=p.copy();other[:,0,98:]=0;other[:,0,98]=32/130
 b=matrix_comparison(p,other)
 assert b['action']['mean_js']['mean']>0 and b['video']['mean_js']['mean']==0
