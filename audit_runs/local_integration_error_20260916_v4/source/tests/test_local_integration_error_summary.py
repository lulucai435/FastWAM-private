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
