import sys
import json
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/libero'))
from local_integration_error_core import candidates,convergence_diagnostic,diagnostics,euler_trajectories,estimate_error,wrms


def test_expansions_clipping_and_jump():
    cs=candidates(.5,.4)
    assert len(cs)==6 and cs[-1]['h']==-.4
    assert cs[0]['h']==pytest.approx(-.05)
    assert cs[4]['clipped'] and cs[4]['h']==-.4
    assert cs[4]['effective_rho']==pytest.approx(4)


def test_zero_extra_field_call_and_vector_sign():
    # dx/dsigma = sigma: exact Euler-reference is -h^2/2,
    # specified estimator is +h^2/2; their norm must agree.
    x=np.zeros((32,7));prev=np.full_like(x,.7);cur=np.full_like(x,.6);h=-.1
    trial,hat,scale=estimate_error(x,prev,cur,.7,.6,h)
    reference=x+(.6*h+h*h/2)
    np.testing.assert_allclose(trial-reference,-hat,atol=1e-16)
    result=diagnostics(x,prev,cur,.7,.6,h,reference)
    assert result['est_error']==pytest.approx(result['true_error'])
    assert result['arm_est_error']==pytest.approx(result['gripper_est_error'])


def test_same_start_independent_branches_and_cached_first_velocity():
    calls=[]
    def field(sigma,x):
        calls.append(sigma.copy());return np.ones_like(x)*2
    start=np.ones((2,3,7));original=start.copy()
    trace=euler_trajectories(field,start,[.8,.6],[.4,0],10,initial_velocity=np.full_like(start,2))
    assert len(calls)==trace['field_calls']==9
    np.testing.assert_array_equal(trace['x'][0],original)
    np.testing.assert_array_equal(start,original)
    np.testing.assert_allclose(trace['x'][-1,0],.2)
    np.testing.assert_allclose(trace['x'][-1,1],-.2)
    assert trace['x'].shape[0]==11 and trace['v'].shape[0]==10


def test_dense_euler_convergence_and_wrms_common_scale():
    def field(sigma,x):return np.broadcast_to(sigma[:,None,None],x.shape)
    endpoints=[]
    for n in [50,100,200]:endpoints.append(euler_trajectories(field,np.zeros((1,2,7)),[1],[0],n)['x'][-1,0])
    assert np.linalg.norm(endpoints[2]+.5)<np.linalg.norm(endpoints[1]+.5)<np.linalg.norm(endpoints[0]+.5)
    scale=np.full((2,7),.01);trial=np.full((2,7),-1.)
    result=convergence_diagnostic(trial,scale,*endpoints)
    assert result['reference_resolved']
    assert wrms(np.full((2,7),.01),scale)==1


def test_invalid_steps():
    with pytest.raises(ValueError):candidates(.5,0)
    with pytest.raises(ValueError):estimate_error(np.zeros(7),np.zeros(7),np.zeros(7),.6,.5,-.6)


def test_fixed_collection_exact_local_starts_and_no_controller():
    from collect_local_integration_error import collect_state
    def field(sigma,x):return np.broadcast_to(sigma[:,None,None],x.shape)
    result=collect_state(field,np.zeros((2,7)),np.linspace(1,0,11))
    assert len(result['rows'])==54 and result['estimator_extra_nfe']==0
    assert result['field_invocations']==704
    for n,trace in result['local_references'].items():
        assert n in (50,100,200)
        for i,row in enumerate(result['rows']):
            np.testing.assert_array_equal(trace['x'][0,i],result['anchor_x'][row['k']])
            assert trace['sigma'][0,i]==row['sigma_cur']
            assert trace['sigma'][-1,i]==pytest.approx(row['sigma_cur']+row['candidate_h'])
            assert row['est_error']==pytest.approx(row['true_error'],rel=.03)


def test_saved_state_passes_independent_trajectory_verifier(tmp_path):
    from collect_local_integration_error import collect_state,save_state
    from verify_local_integration_error import verify_state
    def field(sigma,x):return np.broadcast_to(sigma[:,None,None],x.shape)
    result=collect_state(field,np.zeros((2,7)),np.linspace(1,0,11))
    output=tmp_path/'state'
    metadata={'state_id':'s','suite':'suite','task_id':0,'episode_id':0,'task_description':'task'}
    save_state(result,output,metadata)
    assert verify_state(output)=={'state_id':'s','suite':'suite','task':'task','samples':54}


def test_save_state_serializes_numpy_scalar_diagnostics(tmp_path):
    from collect_local_integration_error import save_state
    trace={'sigma':np.array([[1.]]),'x':np.zeros((1,1,1)),'v':np.zeros((1,1,1))}
    result={'rows':[{'reference_resolved':np.bool_(True),'value':np.float32(1.25)}],
            'anchor_sigma':np.array([1.,0.]),'anchor_x':np.zeros((2,1)),'anchor_v':np.zeros((1,1)),
            'full_references':{50:trace},'local_references':{},'full_convergence':{},
            'field_invocations':np.int64(1),'logical_action_nfe':np.int64(1),'estimator_extra_nfe':0}
    output=tmp_path/'state'
    save_state(result,output,{'state_id':'s','suite':'suite','task_id':0,'episode_id':0,'task_description':'task'})
    payload=json.loads((output/'state.json').read_text())
    assert payload['samples'][0]['reference_resolved'] is True
    assert payload['samples'][0]['value']==pytest.approx(1.25)
    assert payload['field_invocations']==1


def test_frozen_external_inputs_are_revalidated(tmp_path):
    from prepare_local_integration_error_audit import array_hash,file_hash,validate_frozen_inputs
    observation=tmp_path/'observation.npz'
    normalized=np.arange(3,dtype=np.float32);raw=np.arange(3,dtype=np.float64)
    image=np.arange(12,dtype=np.uint8).reshape(2,2,3)
    np.savez(observation,normalized_proprio=normalized,raw_proprio=raw,image_agentview=image)
    checkpoint=tmp_path/'model.pt';checkpoint.write_bytes(b'fixed-checkpoint')
    noise=np.random.RandomState(0)  # ensure this unrelated RNG cannot affect torch noise
    del noise
    import torch
    action_noise=torch.randn((1,2,7),generator=torch.Generator().manual_seed(9),dtype=torch.float32)[0].numpy()
    sample={'state_id':'s','checkpoint':str(checkpoint),'observation_file':str(observation),
            'observation_sha256':file_hash(observation),'normalized_proprio_hash':array_hash(normalized),
            'raw_proprio_hash':array_hash(raw),'image_hashes':{'image_agentview':array_hash(image)},
            'action_horizon':2,'action_dim':7,'seed':9,'noise_hash':array_hash(action_noise)}
    payload={'samples':[sample],'checkpoint_sha256':{str(checkpoint):file_hash(checkpoint)}}
    report=validate_frozen_inputs(payload,tmp_path/'verified',expected_states=1)
    assert report['observations_verified']==report['noise_verified']==1
    assert (tmp_path/'verified/INPUTS_VERIFIED.json').is_file()
    np.savez(observation,normalized_proprio=normalized+1,raw_proprio=raw,image_agentview=image)
    with pytest.raises(AssertionError):validate_frozen_inputs(payload,expected_states=1)
