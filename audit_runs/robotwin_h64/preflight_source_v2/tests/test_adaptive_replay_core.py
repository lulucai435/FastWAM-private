import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/libero'))
from adaptive_replay_core import (
    audit_adaptive_trajectory,
    estimated_candidate,
    integrate_fixed_schedule,
    run_adaptive_trajectory,
    select_largest_connected_safe_step,
)


class Field:
    def __init__(self):
        self.calls=[];self.network_calls=1

    def __call__(self,sigma,x):
        sigma=np.asarray(sigma,dtype=np.float32);self.calls.append((sigma.copy(),np.asarray(x).copy()))
        self.network_calls+=1
        return np.broadcast_to(sigma.reshape((-1,)+(1,)*(np.asarray(x).ndim-1)),np.asarray(x).shape).copy()


def shifted_schedule(steps=10,shift=5):
    u=np.linspace(1,0,steps+1);return shift*u/(1+(shift-1)*u)


def test_cached_estimator_and_largest_safe_step_use_no_field():
    x=np.ones((2,7),dtype=np.float32);vp=np.ones_like(x)*.7;vc=np.ones_like(x)*.5
    trial,hat,scale,error=estimated_candidate(.1,x,vp,vc,.7,.5)
    assert trial.shape==hat.shape==scale.shape==x.shape and error>0
    selected=select_largest_connected_safe_step(x,vp,vc,.7,.5,.2,rho_max=4)
    assert 0<selected['q_selected']<=.5
    assert selected['estimated_error']<=1
    assert selected['estimator_extra_nfe']==0
    assert selected['monotonic']


def test_bootstrap_uses_actual_fixed10_interval_and_path_reaches_zero():
    field=Field();noise=np.zeros((2,7),dtype=np.float32);sigmas=shifted_schedule()
    result=run_adaptive_trajectory(field,noise,sigmas,first_velocity=np.ones_like(noise))
    assert result['sigma'][0]==1 and result['sigma'][-1]==0
    assert result['steps'][0]['q_selected']==pytest.approx(1-sigmas[1])
    assert result['steps'][0]['search_mode']=='fixed10-bootstrap'
    assert result['adaptive_nfe']==result['num_adaptive_steps']==len(result['v'])
    assert len(field.calls)==result['adaptive_nfe']-1
    for previous,current in zip(result['steps'],result['steps'][1:]):
        assert current['q_selected']<=4*current['q_prev']+1e-12
        assert current['estimated_error']<=1
        assert current['estimator_extra_nfe']==0
    assert result['steps'][-1]['reaches_zero']


def test_posthoc_references_start_at_exact_adaptive_anchors():
    field=Field();noise=np.zeros((2,7),dtype=np.float32);first=np.ones_like(noise);sigmas=shifted_schedule()
    adaptive=run_adaptive_trajectory(field,noise,sigmas,first_velocity=first)
    fixed=integrate_fixed_schedule(field,noise,sigmas,first)
    frozen_sigma=adaptive['sigma'].copy();frozen_x=adaptive['x'].copy();before_steps=[dict(row) for row in adaptive['steps']]
    audit=audit_adaptive_trajectory(field,noise,first,adaptive,fixed)
    np.testing.assert_array_equal(adaptive['sigma'],frozen_sigma);np.testing.assert_array_equal(adaptive['x'],frozen_x)
    assert adaptive['steps']==before_steps
    assert audit['audit_network_calls']==49+99+199
    assert audit['reference_branches']==adaptive['num_adaptive_steps']+1
    for n,trace in audit['references'].items():
        assert n in (50,100,200)
        np.testing.assert_array_equal(trace['x'][0,0],noise)
        for index in range(adaptive['num_adaptive_steps']):
            np.testing.assert_array_equal(trace['x'][0,index+1],adaptive['x'][index])
            np.testing.assert_array_equal(trace['v'][0,index+1],adaptive['v'][index])
            assert trace['sigma'][0,index+1]==adaptive['sigma'][index]
            assert trace['sigma'][-1,index+1]==pytest.approx(adaptive['sigma'][index+1])
    assert len(audit['steps'])==adaptive['num_adaptive_steps']
    assert audit['steps'][0]['estimated_error'] is None
    assert all(row['estimated_error']<=1 for row in audit['steps'][1:])
    assert audit['endpoint']['adaptive_vs_dense_wrms']>=0


def test_collection_nfe_accounting_and_state_artifact(tmp_path):
    import json
    from collect_adaptive_replay import collect_state,save_state
    field=Field();noise=np.zeros((2,7),dtype=np.float32);first=np.ones_like(noise);sigmas=shifted_schedule()
    result=collect_state(field,noise,sigmas,first)
    assert result['summary']['fixed_nfe']==10
    assert result['summary']['estimator_extra_nfe']==0
    assert result['network']['adaptive_additional_network_calls']==result['summary']['adaptive_nfe']-1
    assert result['network']['fixed10_additional_network_calls']==9
    assert result['network']['audit_reference_network_calls']==347
    target=tmp_path/'state';metadata={'state_id':'s','suite':'suite','task_id':0,'episode_id':0,'task_description':'task'}
    save_state(result,target,metadata);payload=json.loads((target/'state.json').read_text())
    assert payload['summary']['state_id']=='s'
    assert payload['controller_independence'].startswith('adaptive trajectory completed')
    with np.load(target/'trajectories.npz') as arrays:
        assert arrays['adaptive_sigma'][0]==1 and arrays['adaptive_sigma'][-1]==0
    from verify_adaptive_replay import verify_state
    checked=verify_state(target)
    assert checked['state_id']=='s' and checked['controller_steps']>0
