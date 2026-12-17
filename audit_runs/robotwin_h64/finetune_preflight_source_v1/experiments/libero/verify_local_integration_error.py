"""Verify numerical, trajectory, NFE, and output contracts for the finished audit."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from local_integration_error_core import candidates, convergence_diagnostic, diagnostics, estimate_error


RHO_LABELS = {'0.5', '1.0', '2.0', '4.0', '8.0', 'jump-to-end'}
REQUIRED_SAMPLE_COLUMNS = {
    'state_id', 'task', 'suite', 'sigma_prev', 'sigma_cur', 'h_prev', 'rho',
    'candidate_h', 'est_error', 'true_error', 'accepted_est', 'safe_true',
    'false_accept', 'underestimation_ratio', 'arm_est_error', 'arm_true_error',
    'gripper_est_error', 'gripper_true_error', 'reference_resolved',
}


def close(left, right, atol=1e-6):
    np.testing.assert_allclose(float(left), float(right), rtol=1e-6, atol=atol)


def verify_state(state_dir):
    record=json.loads((state_dir/'state.json').read_text());rows=record['samples']
    assert len(rows)==54 and record['field_invocations']==704
    assert record['logical_action_nfe']==19095 and record['estimator_extra_nfe']==0
    assert REQUIRED_SAMPLE_COLUMNS<=set(rows[0])
    assert {(int(row['k']),row['rho']) for row in rows}=={(k,rho) for k in range(1,10) for rho in RHO_LABELS}
    with np.load(state_dir/'trajectories.npz',allow_pickle=False) as arrays:
        anchor_sigma=arrays['anchor_sigma'];anchor_x=arrays['anchor_x'];anchor_v=arrays['anchor_v']
        assert anchor_sigma.shape==(11,) and anchor_x.shape[0]==11 and anchor_v.shape[0]==10
        assert anchor_x.shape[1:]==anchor_v.shape[1:] and anchor_x.shape[-1]==7
        assert anchor_sigma[0]==1 and anchor_sigma[-1]==0 and np.all(np.diff(anchor_sigma)<0)
        for n in (50,100,200):
            full_sigma=arrays[f'full_{n}_sigma'];full_x=arrays[f'full_{n}_x'];full_v=arrays[f'full_{n}_v']
            local_sigma=arrays[f'local_{n}_sigma'];local_x=arrays[f'local_{n}_x'];local_v=arrays[f'local_{n}_v']
            assert full_sigma.shape==(n+1,1) and full_x.shape[:2]==(n+1,1) and full_v.shape[:2]==(n,1)
            assert local_sigma.shape==(n+1,54) and local_x.shape[:2]==(n+1,54) and local_v.shape[:2]==(n,54)
            np.testing.assert_array_equal(full_x[0,0],anchor_x[0]);np.testing.assert_array_equal(full_v[0,0],anchor_v[0])
            assert full_sigma[0,0]==1 and full_sigma[-1,0]==0
            assert np.isfinite(full_x).all() and np.isfinite(full_v).all()
            assert np.isfinite(local_x).all() and np.isfinite(local_v).all()
        for branch,row in enumerate(rows):
            k=int(row['k']);sigma_prev=float(row['sigma_prev']);sigma_cur=float(row['sigma_cur']);h=float(row['candidate_h'])
            assert sigma_prev==anchor_sigma[k-1] and sigma_cur==anchor_sigma[k]
            expected=next(item for item in candidates(sigma_prev,sigma_cur) if item['rho']==row['rho'])
            close(expected['h'],h,1e-12);close(expected['requested_h'],row['requested_h'],1e-12)
            assert bool(expected['clipped'])==bool(row['clipped'])
            for n in (50,100,200):
                np.testing.assert_array_equal(arrays[f'local_{n}_x'][0,branch],anchor_x[k])
                np.testing.assert_array_equal(arrays[f'local_{n}_v'][0,branch],anchor_v[k])
                close(arrays[f'local_{n}_sigma'][0,branch],sigma_cur,1e-12)
                close(arrays[f'local_{n}_sigma'][-1,branch],sigma_cur+h,1e-12)
            recomputed=diagnostics(anchor_x[k],anchor_v[k-1],anchor_v[k],sigma_prev,sigma_cur,h,
                                   arrays['local_200_x'][-1,branch])
            for key in ('est_error','true_error','underestimation_ratio','arm_est_error','arm_true_error',
                        'gripper_est_error','gripper_true_error'):
                close(recomputed[key],row[key])
            for key in ('accepted_est','safe_true','false_accept','underestimated'):
                assert bool(recomputed[key])==bool(row[key])
            trial,_,scale=estimate_error(anchor_x[k],anchor_v[k-1],anchor_v[k],sigma_prev,sigma_cur,h)
            convergence=convergence_diagnostic(trial,scale,*[arrays[f'local_{n}_x'][-1,branch] for n in (50,100,200)])
            for key in ('ref_delta_50_100','ref_delta_100_200','ref_delta_to_candidate_error'):
                close(convergence[key],row[key])
            assert bool(convergence['reference_resolved'])==bool(row['reference_resolved'])
    return {'state_id':record['state']['state_id'],'suite':record['state']['suite'],
            'task':record['state']['task'],'samples':len(rows)}


def read_csv(path):
    with path.open(newline='') as stream:return list(csv.DictReader(stream))


def verify(raw,audit):
    state_dirs=sorted(path.parent for path in (raw/'states').glob('*/state.json'))
    assert len(state_dirs)==72 and len({path.name for path in state_dirs})==72
    states=[verify_state(path) for path in state_dirs]
    samples=read_csv(audit/'audit_samples.csv')
    assert len(samples)==3888 and REQUIRED_SAMPLE_COLUMNS<=set(samples[0])
    assert len({(row['state_id'],row['k'],row['rho']) for row in samples})==3888
    assert {row['state_id'] for row in samples}=={state['state_id'] for state in states}
    assert len({state['task'] for state in states})==12 and len({state['suite'] for state in states})==4
    required={'README.md','audit_summary.csv','audit_by_rho.csv','audit_by_sigma.csv',
              'audit_by_task.csv','audit_by_suite.csv','reference_convergence.csv'}
    assert all((audit/name).is_file() and (audit/name).stat().st_size for name in required)
    plots=list((audit/'plots').glob('*.png'));assert len(plots)==5 and all(path.stat().st_size for path in plots)
    convergence=read_csv(audit/'reference_convergence.csv');assert len(convergence)==72
    assert all(int(row['field_invocations'])==704 and int(row['logical_action_nfe'])==19095
               and int(row['estimator_extra_nfe'])==0 for row in convergence)
    by_rho=read_csv(audit/'audit_by_rho.csv');assert {row['rho'] for row in by_rho}==RHO_LABELS
    report={'verified':True,'states':72,'tasks':12,'suites':4,'samples':3888,
            'trajectories_verified':72,'plots_verified':5,'field_invocations_per_state':704,
            'logical_action_nfe_per_state':19095,'estimator_extra_nfe':0}
    (audit/'VERIFICATION.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps(report,indent=2));return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,required=True);parser.add_argument('--audit',type=Path,required=True)
    args=parser.parse_args();verify(args.raw,args.audit)


if __name__=='__main__':main()
