import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/libero'))
from summarize_local_integration_error import metrics,sigma_region


def rows():
    return [dict(state_id='x',k=i,candidate_h=-.1,est_error=a,true_error=b,reference_resolved=r)
            for i,(a,b,r) in enumerate([(.5,.8,True),(.9,2,True),(2,1.5,True),(.4,3,False)])]


def test_far_denominator_and_unresolved_cases():
    result=metrics(rows())
    assert result['accepted_reference_resolved']==2
    assert result['far_resolved']==.5
    assert result['accepted_reference_unresolved']==1
    assert result['unresolved_proxy_far_lower']==pytest.approx(1/3)
    assert result['unresolved_proxy_far_upper']==pytest.approx(2/3)
    assert result['underestimated_candidates']==2
    assert result['under_ratio_max']==pytest.approx(2/.9)


def test_no_accept_is_undefined_not_zero():
    result=metrics([dict(state_id='x',k=0,candidate_h=-.1,est_error=2,true_error=3,reference_resolved=True)])
    assert result['far_resolved'] is None
    assert result['pearson'] is None


def test_sigma_boundaries_are_unambiguous():
    assert sigma_region(1)=='[0.8,1.0]'
    assert sigma_region(.8)=='[0.8,1.0]'
    assert sigma_region(.6)=='[0.6,0.8)'
    assert sigma_region(0)=='[0.0,0.2)'


def test_full_finalize_contract_for_72_states(tmp_path):
    from finalize_local_integration_error import finalize
    raw=tmp_path/'raw';ratios=['0.5','1.0','2.0','4.0','8.0','jump-to-end']
    for state_index in range(72):
        state_id=f's{state_index:03d}';suite=f'suite{state_index%4}';task=f'task{state_index%12}'
        samples=[]
        for k in range(1,10):
            sigma_cur=1-.1*k
            for ratio_index,rho in enumerate(ratios):
                est=.2+.03*k+.02*ratio_index;actual=est*(1.1+.01*ratio_index)
                samples.append({'state_id':state_id,'suite':suite,'task_id':state_index%12,
                                'episode_id':state_index//2,'task':task,'k':k,
                                'sigma_prev':sigma_cur+.1,'sigma_cur':sigma_cur,'h_prev':-.1,
                                'rho':rho,'candidate_h':-min(sigma_cur,.05*(2**min(ratio_index,4))),
                                'est_error':est,'true_error':actual,'accepted_est':est<=1,
                                'safe_true':actual<=1,'false_accept':est<=1 and actual>1,
                                'underestimation_ratio':actual/(est+1e-12),'underestimated':actual>est,
                                'clipped':False,'reference_resolved':True,
                                'arm_est_error':est,'arm_true_error':actual,
                                'gripper_est_error':est,'gripper_true_error':actual})
        record={'state':{'state_id':state_id,'suite':suite,'task_id':state_index%12,
                         'episode_id':state_index//2,'task':task},'samples':samples,
                'full_convergence':{'endpoint_rmse_50_100':.01,'endpoint_rmse_100_200':.005},
                'field_invocations':704,'logical_action_nfe':19095,'estimator_extra_nfe':0}
        target=raw/'states'/state_id;target.mkdir(parents=True)
        (target/'state.json').write_text(json.dumps(record))
    output=tmp_path/'audit';result=finalize(raw,output)
    assert result=={'states':72,'samples':3888,'resolved':3888}
    required={'README.md','audit_samples.csv','audit_summary.csv','audit_by_rho.csv',
              'audit_by_sigma.csv','audit_by_task.csv','reference_convergence.csv'}
    assert required<={path.name for path in output.iterdir()}
    assert len(list((output/'plots').glob('*.png')))==5
    readme=(output/'README.md').read_text()
    assert '72 across 12 tasks and 4 suites' in readme
    assert 'zero extra Action-DiT calls' in readme
