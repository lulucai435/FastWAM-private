"""Collect and save one offline adaptive trajectory plus post-hoc references."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from adaptive_replay_core import (
    RHO_MAX,
    audit_adaptive_trajectory,
    integrate_fixed_schedule,
    run_adaptive_trajectory,
)
from collect_local_integration_error import _json_default


def collect_state(field, noise, proper10_sigmas, first_velocity, rho_max=RHO_MAX):
    before=getattr(field,'network_calls',None)
    adaptive=run_adaptive_trajectory(
        field,noise,proper10_sigmas,first_velocity=first_velocity,rho_max=rho_max,
    )
    after_adaptive=getattr(field,'network_calls',None)
    fixed10=integrate_fixed_schedule(field,noise,proper10_sigmas,first_velocity)
    after_fixed=getattr(field,'network_calls',None)
    audit=audit_adaptive_trajectory(field,noise,first_velocity,adaptive,fixed10)
    after_audit=getattr(field,'network_calls',None)
    controller_steps=[row for row in audit['steps'] if row['controller_step']]
    resolved=[row for row in controller_steps if row['reference_resolved']]
    false_accepts=[row for row in resolved if row['false_accept']]
    rhos=np.array([row['rho_selected'] for row in controller_steps],dtype=np.float64)
    summary={
        'adaptive_nfe':adaptive['adaptive_nfe'],'fixed_nfe':10,
        'nfe_reduction':1-adaptive['adaptive_nfe']/10,
        'num_adaptive_steps':adaptive['num_adaptive_steps'],
        'final_endpoint_error_vs_dense':audit['endpoint']['adaptive_vs_dense_wrms'],
        'final_endpoint_error_vs_fixed10':audit['endpoint']['adaptive_vs_fixed10_wrms'],
        'fixed10_endpoint_error_vs_dense':audit['endpoint']['fixed10_vs_dense_wrms'],
        'max_true_local_error':max(row['true_error'] for row in controller_steps),
        'adaptive_false_accept_count':len(false_accepts),
        'adaptive_controller_steps':len(controller_steps),
        'resolved_controller_steps':len(resolved),
        'unresolved_controller_steps':len(controller_steps)-len(resolved),
        'adaptive_path_far':len(false_accepts)/len(resolved) if resolved else None,
        'rho_mean':float(rhos.mean()),'rho_median':float(np.median(rhos)),
        'rho_max_observed':float(rhos.max()),
        'rho_cap_hit_count':sum(row['rho_cap_hit'] for row in controller_steps),
        'nonmonotonic_search_count':sum(not row['monotonic'] for row in controller_steps),
        'estimator_extra_nfe':0,
    }
    network={
        'captured_first_forward':1,
        'adaptive_additional_network_calls':None if before is None else after_adaptive-before,
        'fixed10_additional_network_calls':None if after_adaptive is None else after_fixed-after_adaptive,
        'audit_reference_network_calls':None if after_fixed is None else after_audit-after_fixed,
        'audit_reference_logical_nfe':audit['audit_logical_nfe'],
        'total_actual_network_calls':after_audit,
    }
    if network['adaptive_additional_network_calls'] is not None:
        assert network['adaptive_additional_network_calls']==adaptive['adaptive_nfe']-1
        assert network['fixed10_additional_network_calls']==9
        assert network['audit_reference_network_calls']==49+99+199
    return {'adaptive':adaptive,'fixed10':fixed10,'audit':audit,'summary':summary,'network':network}


def save_state(result,output,state_metadata):
    output=Path(output)
    if output.exists():raise FileExistsError(f'Refusing to overwrite state attempt: {output}')
    output.mkdir(parents=True)
    adaptive=result['adaptive'];fixed10=result['fixed10'];audit=result['audit']
    arrays={
        'adaptive_sigma':adaptive['sigma'],'adaptive_x':adaptive['x'],'adaptive_v':adaptive['v'],
        'fixed10_sigma':fixed10['sigma'],'fixed10_x':fixed10['x'],'fixed10_v':fixed10['v'],
    }
    for n,trace in audit['references'].items():
        for key in ('sigma','x','v'):arrays[f'reference_{n}_{key}']=trace[key]
    np.savez_compressed(output/'trajectories.npz',**arrays)
    public={key:state_metadata[key] for key in ('state_id','suite','task_id','episode_id')}
    public['task']=state_metadata['task_description']
    steps=[public|row for row in audit['steps']]
    payload={'state':public,'summary':public|result['summary'],'steps':steps,
             'endpoint':public|audit['endpoint'],'network':result['network'],
             'reference_layout':'branch 0 is full sigma1-to-0 endpoint; branch i+1 audits adaptive step i',
             'controller_independence':'adaptive trajectory completed before any dense reference call',
             'endpoint_velocity':'not evaluated at sigma0; v arrays contain Euler left endpoints'}
    (output/'state.json').write_text(json.dumps(payload,indent=2,sort_keys=True,default=_json_default)+'\n')
