"""Independent verification of Phase-2 paths, references, metrics, and artifacts."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from adaptive_replay_core import endpoint_diagnostics,estimated_candidate
from local_integration_error_core import ATOL,RTOL,convergence_diagnostic,wrms

FLOAT32_ATOL=1e-5
FLOAT32_RTOL=1e-5


def close(left,right,atol=FLOAT32_ATOL,rtol=FLOAT32_RTOL):
    np.testing.assert_allclose(float(left),float(right),atol=atol,rtol=rtol)


def verify_state(state_dir):
    record=json.loads((state_dir/'state.json').read_text());summary=record['summary'];steps=record['steps']
    with np.load(state_dir/'trajectories.npz',allow_pickle=False) as arrays:
        sigma=arrays['adaptive_sigma'];x=arrays['adaptive_x'];v=arrays['adaptive_v']
        fixed_sigma=arrays['fixed10_sigma'];fixed_x=arrays['fixed10_x'];fixed_v=arrays['fixed10_v']
        assert sigma[0]==1 and sigma[-1]==0 and np.all(np.diff(sigma)<0)
        assert len(x)==len(sigma)==len(v)+1==len(steps)+1
        assert x.shape[1:]==v.shape[1:] and x.shape[-1]==7
        assert fixed_sigma.shape==(11,) and fixed_x.shape[0]==11 and fixed_v.shape[0]==10
        assert fixed_sigma[0]==1 and fixed_sigma[-1]==0 and np.all(np.diff(fixed_sigma)<0)
        assert summary['adaptive_nfe']==len(v)==summary['num_adaptive_steps']
        assert summary['fixed_nfe']==10 and summary['estimator_extra_nfe']==0
        close(steps[0]['q_selected'],fixed_sigma[0]-fixed_sigma[1],atol=1e-8)
        assert not steps[0]['controller_step'] and steps[0]['estimated_error'] is None
        false_accepts=0;resolved=0
        for index,row in enumerate(steps):
            assert int(row['step_idx'])==index
            close(row['sigma_prev'],sigma[index],atol=1e-8);close(row['sigma_cur'],sigma[index+1],atol=1e-8)
            q=float(row['q_selected']);close(q,sigma[index]-sigma[index+1],atol=1e-8)
            np.testing.assert_allclose(x[index+1],x[index]-q*v[index],atol=FLOAT32_ATOL,rtol=FLOAT32_RTOL)
            if index:
                assert row['controller_step'] and q<=min(sigma[index],4*float(row['q_prev']))+1e-9
                trial,tau,scale,estimated=estimated_candidate(
                    q,x[index],v[index-1],v[index],sigma[index-1],sigma[index],
                )
                close(estimated,row['estimated_error'])
                close(wrms(tau[...,:6],scale[...,:6]),row['arm_est_error'])
                close(wrms(tau[...,6:],scale[...,6:]),row['gripper_est_error'])
                assert estimated<=1+FLOAT32_ATOL
                close(row['rho_selected'],q/float(row['q_prev']))
                assert row['rho_selected']<=4+1e-8
                q_max=min(float(sigma[index]),4*float(row['q_prev']))
                assert bool(row['rho_cap_hit'])==(abs(q-q_max)<=1e-8*max(1,q_max))
            trial=x[index]-q*v[index];scale=ATOL+RTOL*np.maximum(np.abs(x[index]),np.abs(trial))
            reference=arrays['reference_200_x'][-1,index+1];difference=trial-reference
            true_error=wrms(difference,scale);close(true_error,row['true_error'])
            close(wrms(difference[...,:6],scale[...,:6]),row['arm_true_error'])
            close(wrms(difference[...,6:],scale[...,6:]),row['gripper_true_error'])
            convergence=convergence_diagnostic(
                trial,scale,*[arrays[f'reference_{n}_x'][-1,index+1] for n in (50,100,200)],
            )
            for key in ('ref_delta_50_100','ref_delta_100_200','ref_delta_to_candidate_error'):
                close(convergence[key],row[key])
            assert bool(convergence['reference_resolved'])==bool(row['reference_resolved'])
            if index and row['reference_resolved']:
                resolved+=1;false_accepts+=int(true_error>1)
                assert bool(row['false_accept'])==(true_error>1)
        branches=len(steps)+1
        for n in (50,100,200):
            rs=arrays[f'reference_{n}_sigma'];rx=arrays[f'reference_{n}_x'];rv=arrays[f'reference_{n}_v']
            assert rs.shape==(n+1,branches) and rx.shape[:2]==(n+1,branches) and rv.shape[:2]==(n,branches)
            np.testing.assert_array_equal(rx[0,0],fixed_x[0]);np.testing.assert_array_equal(rv[0,0],fixed_v[0])
            assert rs[0,0]==1 and rs[-1,0]==0
            for index in range(len(steps)):
                np.testing.assert_array_equal(rx[0,index+1],x[index]);np.testing.assert_array_equal(rv[0,index+1],v[index])
                close(rs[0,index+1],sigma[index],atol=1e-8);close(rs[-1,index+1],sigma[index+1],atol=1e-8)
            assert np.isfinite(rx).all() and np.isfinite(rv).all()
        dense=arrays['reference_200_x'][-1,0]
        endpoint={
            **{f'adaptive_vs_dense_{key}':value for key,value in endpoint_diagnostics(x[-1],dense).items()},
            **{f'fixed10_vs_dense_{key}':value for key,value in endpoint_diagnostics(fixed_x[-1],dense).items()},
            **{f'adaptive_vs_fixed10_{key}':value for key,value in endpoint_diagnostics(x[-1],fixed_x[-1]).items()},
        }
        for key,value in endpoint.items():close(value,record['endpoint'][key])
    assert summary['resolved_controller_steps']==resolved
    assert summary['adaptive_false_accept_count']==false_accepts
    assert record['network']['adaptive_additional_network_calls']==summary['adaptive_nfe']-1
    assert record['network']['fixed10_additional_network_calls']==9
    assert record['network']['audit_reference_network_calls']==347
    return {'state_id':record['state']['state_id'],'steps':len(steps),'controller_steps':len(steps)-1,
            'resolved':resolved,'false_accepts':false_accepts}


def read_csv(path):
    with path.open(newline='') as stream:return list(csv.DictReader(stream))


def verify(raw,output):
    state_dirs=sorted(path.parent for path in (raw/'states').glob('*/state.json'))
    assert len(state_dirs)==72 and len({path.name for path in state_dirs})==72
    checked=[verify_state(path) for path in state_dirs]
    records=[json.loads((path/'state.json').read_text()) for path in state_dirs]
    states=read_csv(output/'adaptive_states.csv');steps=read_csv(output/'adaptive_steps.csv')
    assert len(states)==72 and len({row['state_id'] for row in states})==72
    assert len({row['task'] for row in states})==12 and len({row['suite'] for row in states})==4
    assert len(steps)==sum(row['steps'] for row in checked)
    assert sum(str(row['controller_step']).lower()=='true' for row in steps)==sum(row['controller_steps'] for row in checked)
    required_step_columns={'state_id','task','suite','step_idx','sigma_prev','sigma_cur','q_prev',
                           'q_selected','rho_selected','estimated_error','true_error','false_accept','rho_cap_hit'}
    assert required_step_columns<=set(steps[0])
    required={'README.md','adaptive_summary.csv','adaptive_by_task.csv','adaptive_by_suite.csv',
              'adaptive_by_sigma.csv','endpoint_errors.csv','reference_convergence.csv','phase1_comparison.csv'}
    assert all((output/name).is_file() and (output/name).stat().st_size for name in required)
    plots=list((output/'plots').glob('*.png'));assert len(plots)==6 and all(path.stat().st_size for path in plots)
    assert len(read_csv(output/'endpoint_errors.csv'))==72
    assert len(read_csv(output/'reference_convergence.csv'))==len(steps)+72
    summary=read_csv(output/'adaptive_summary.csv');assert len(summary)==1;summary=summary[0]
    nfe=np.array([record['summary']['adaptive_nfe'] for record in records],dtype=np.float64)
    close(summary['nfe_mean'],nfe.mean());close(summary['nfe_median'],np.median(nfe))
    close(summary['fraction_nfe_lt_10'],np.mean(nfe<10));close(summary['fraction_nfe_le_5'],np.mean(nfe<=5))
    resolved_total=sum(row['resolved'] for row in checked);false_total=sum(row['false_accepts'] for row in checked)
    close(summary['adaptive_path_far'],false_total/resolved_total if resolved_total else 0)
    assert int(summary['resolved_steps'])==resolved_total and int(summary['false_accepts'])==false_total
    assert (raw/'RAW_COMPLETE.json').is_file()
    marker=json.loads((raw/'RAW_COMPLETE.json').read_text())
    assert marker['states']==72 and marker['no_environment'] and marker['no_training']
    inputs=json.loads((raw/'INPUTS_VERIFIED.json').read_text())
    assert inputs['states']==72 and inputs['observations_verified']==72 and inputs['noise_verified']==72
    report={'verified':True,'states':72,'adaptive_steps':len(steps),
            'controller_steps':sum(row['controller_steps'] for row in checked),
            'resolved_controller_steps':resolved_total,'false_accepts':false_total,
            'plots_verified':6,'estimator_extra_nfe':0,
            'float32_recompute_atol':FLOAT32_ATOL,'float32_recompute_rtol':FLOAT32_RTOL}
    (output/'VERIFICATION.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps(report,indent=2));return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--raw',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();verify(args.raw,args.output)


if __name__=='__main__':main()
