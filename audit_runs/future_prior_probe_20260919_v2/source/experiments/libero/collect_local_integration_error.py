"""Fixed numerical experiment on a supplied frozen vector field, no controller."""
import json
from pathlib import Path

import numpy as np

from local_integration_error_core import candidates,convergence_diagnostic,diagnostics,euler_trajectories,estimate_error


def _json_default(value):
    """Convert NumPy scalar diagnostics without weakening JSON validation."""
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def collect_state(field,noise,anchor_sigmas):
    """field(sigma[B],x[B,...]) must reuse the same conditioning for every call.

    Every reference uses fixed 50/100/200 subdivisions. No candidate acceptance
    affects integration or the next step. Returned accepted flags are diagnostics.
    """
    x=np.asarray(noise).copy();sigmas=np.asarray(anchor_sigmas,dtype=np.float64)
    if sigmas.shape!=(11,) or sigmas[0]!=1 or sigmas[-1]!=0 or not np.all(np.diff(sigmas)<0):
        raise ValueError('Expected a proper10 anchor schedule from sigma1 to sigma0')
    calls=0;logical_nfe=0
    def counted(sigma,states):
        nonlocal calls,logical_nfe
        calls+=1;logical_nfe+=len(states)
        return np.asarray(field(sigma,states)).copy()
    first=counted(np.array([1.]),x[None])[0]
    anchor_x=[x.copy()];anchor_v=[]
    for k in range(10):
        v=first.copy() if k==0 else counted(sigmas[k:k+1],x[None])[0]
        anchor_v.append(v.copy());x=x+(sigmas[k+1]-sigmas[k])*v;anchor_x.append(x.copy())
    anchor_x=np.stack(anchor_x);anchor_v=np.stack(anchor_v)
    full={n:euler_trajectories(counted,np.asarray(noise)[None],[1.],[0.],n,first[None]) for n in (50,100,200)}
    starts=[];initial_v=[];start_sigmas=[];ends=[];specs=[]
    for k in range(1,10):
        for candidate in candidates(sigmas[k-1],sigmas[k]):
            starts.append(anchor_x[k].copy());initial_v.append(anchor_v[k].copy())
            start_sigmas.append(sigmas[k]);ends.append(max(0.,sigmas[k]+candidate['h']))
            specs.append({'k':k,'sigma_prev':sigmas[k-1],'sigma_cur':sigmas[k],
                          'h_prev':sigmas[k]-sigmas[k-1],**candidate})
    starts=np.stack(starts);initial_v=np.stack(initial_v)
    local={n:euler_trajectories(counted,starts,start_sigmas,ends,n,initial_v) for n in (50,100,200)}
    rows=[]
    before_estimator=(calls,logical_nfe)
    for branch,spec in enumerate(specs):
        k=spec['k'];xp=anchor_x[k];vp=anchor_v[k-1];vc=anchor_v[k]
        trial,_,scale=estimate_error(xp,vp,vc,spec['sigma_prev'],spec['sigma_cur'],spec['h'])
        row=spec|{'candidate_h':spec['h']}|diagnostics(xp,vp,vc,spec['sigma_prev'],spec['sigma_cur'],spec['h'],local[200]['x'][-1,branch])
        row.update(convergence_diagnostic(trial,scale,*[local[n]['x'][-1,branch] for n in (50,100,200)]))
        rows.append(row)
    assert before_estimator==(calls,logical_nfe),'Estimator must not invoke the vector field'
    full_convergence={'endpoint_rmse_50_100':float(np.sqrt(np.mean((full[50]['x'][-1]-full[100]['x'][-1])**2))),
                      'endpoint_rmse_100_200':float(np.sqrt(np.mean((full[100]['x'][-1]-full[200]['x'][-1])**2)))}
    return {'rows':rows,'anchor_sigma':sigmas,'anchor_x':anchor_x,'anchor_v':anchor_v,
            'full_references':full,'local_references':local,'full_convergence':full_convergence,
            'field_invocations':calls,'logical_action_nfe':logical_nfe,'estimator_extra_nfe':0}


def save_state(result,output,state_metadata):
    """Generated audit artifacts only; preserve every attempt without overwrite."""
    output=Path(output)
    if output.exists():raise FileExistsError(f'Refusing to overwrite state attempt: {output}')
    output.mkdir(parents=True)
    arrays={key:result[key] for key in ('anchor_sigma','anchor_x','anchor_v')}
    for kind in ('full','local'):
        for n,trace in result[kind+'_references'].items():
            for key in ('sigma','x','v'):arrays[f'{kind}_{n}_{key}']=trace[key]
    np.savez_compressed(output/'trajectories.npz',**arrays)
    public={key:state_metadata[key] for key in ('state_id','suite','task_id','episode_id')}
    public['task']=state_metadata['task_description']
    payload={'state':public,'samples':[public|row for row in result['rows']],
             'full_convergence':result['full_convergence'],
             'field_invocations':result['field_invocations'],'logical_action_nfe':result['logical_action_nfe'],
             'estimator_extra_nfe':result['estimator_extra_nfe'],
             'endpoint_velocity':'not evaluated at sigma0; v arrays contain Euler left endpoints'}
    (output/'state.json').write_text(json.dumps(payload,indent=2,sort_keys=True,default=_json_default)+'\n')
