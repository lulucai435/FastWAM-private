"""Numerical audit primitives; no model, fitting, oracle labels or controller."""
import numpy as np

RATIOS=(.5,1.,2.,4.,8.)
ATOL=.001
RTOL=.01


def candidates(sigma_prev,sigma_cur):
    if not 0<sigma_cur<sigma_prev<=1:
        raise ValueError('Audit requires 0 < current sigma < previous sigma <= 1')
    previous=sigma_cur-sigma_prev
    return [{'rho':str(r),'requested_h':r*previous,'h':max(r*previous,-sigma_cur),
             'clipped':r*previous < -sigma_cur,'effective_rho':max(r*previous,-sigma_cur)/previous}
            for r in RATIOS]+[{'rho':'jump-to-end','requested_h':-sigma_cur,'h':-sigma_cur,
                               'clipped':False,'effective_rho':-sigma_cur/previous}]


def estimate_error(x_cur,v_prev,v_cur,sigma_prev,sigma_cur,h,atol=ATOL,rtol=RTOL):
    """Only arithmetic on cached velocities: zero calls to any vector field."""
    if atol<=0 or rtol<0 or h>=0 or not 0<sigma_cur<sigma_prev<=1 or sigma_cur+h < -1e-12:
        raise ValueError('Invalid local audit step or tolerance')
    x=np.asarray(x_cur);vp=np.asarray(v_prev);vc=np.asarray(v_cur)
    if x.shape!=vp.shape or x.shape!=vc.shape:raise ValueError('Mismatched state/velocity shapes')
    trial=x+h*vc
    scale=atol+rtol*np.maximum(np.abs(x),np.abs(trial))
    tau_hat=(h*h/2)*(vc-vp)/(sigma_cur-sigma_prev)
    return trial,tau_hat,scale


def wrms(error,scale):
    error=np.asarray(error,dtype=np.float64);scale=np.asarray(scale,dtype=np.float64)
    if error.shape!=scale.shape or np.any(scale<=0):raise ValueError('Invalid WRMS scale')
    return float(np.sqrt(np.mean((error/scale)**2)))


def diagnostics(x_cur,v_prev,v_cur,sigma_prev,sigma_cur,h,x_reference,atol=ATOL,rtol=RTOL):
    trial,hat,scale=estimate_error(x_cur,v_prev,v_cur,sigma_prev,sigma_cur,h,atol,rtol)
    true=trial-np.asarray(x_reference)
    estimated=wrms(hat,scale);actual=wrms(true,scale)
    result={'est_error':estimated,'true_error':actual,'accepted_est':estimated<=1,'safe_true':actual<=1,
            'false_accept':estimated<=1 and actual>1,'underestimation_ratio':actual/(estimated+1e-12),
            'underestimated':actual>estimated}
    if trial.shape[-1]==7:
        for name,part in [('arm',slice(0,6)),('gripper',slice(6,7))]:
            result[name+'_est_error']=wrms(hat[...,part],scale[...,part])
            result[name+'_true_error']=wrms(true[...,part],scale[...,part])
    return result


def euler_trajectories(field,x_start,sigma_start,sigma_end,steps,initial_velocity=None):
    """Independent fixed-step branches, each starting at its supplied exact x.

    x_start: [branches,...]; each branch can have different start/end sigma.
    Saved x contains both endpoints; v contains evaluated left endpoints.
    Optional initial_velocity reuses an already computed v(start,x_start).
    There is no adaptive accept/reject logic and no signal-dependent step size.
    """
    x=np.asarray(x_start).copy();start=np.asarray(sigma_start,dtype=np.float64);end=np.asarray(sigma_end,dtype=np.float64)
    if steps<1 or x.shape[0]!=start.size or start.shape!=end.shape or np.any(end<0) or np.any(end>=start):
        raise ValueError('Invalid dense reference branches')
    sigma=start[None,:]+np.linspace(0,1,steps+1)[:,None]*(end-start)[None,:]
    states=[x.copy()];velocities=[]
    for i in range(steps):
        v=np.asarray(initial_velocity).copy() if i==0 and initial_velocity is not None else np.asarray(field(sigma[i],x)).copy()
        if v.shape!=x.shape or not np.isfinite(v).all():raise ValueError('Invalid reference velocity')
        velocities.append(v)
        delta=(sigma[i+1]-sigma[i]).reshape((-1,)+(1,)*(x.ndim-1)).astype(x.dtype)
        x=x+delta*v.astype(x.dtype);states.append(x.copy())
    return {'sigma':sigma,'x':np.stack(states),'v':np.stack(velocities),'steps':steps,
            'field_calls':steps-int(initial_velocity is not None)}


def convergence_diagnostic(trial,scale,x50,x100,x200):
    error=wrms(np.asarray(trial)-np.asarray(x200),scale)
    d50_100=wrms(np.asarray(x50)-np.asarray(x100),scale)
    d100_200=wrms(np.asarray(x100)-np.asarray(x200),scale)
    ratio=d100_200/(error+1e-12)
    return {'ref_delta_50_100':d50_100,'ref_delta_100_200':d100_200,
            'ref_delta_to_candidate_error':ratio,'reference_resolved':ratio<=.1,
            'reference_rule':'100vs200 difference <=10% of measured candidate error; otherwise unresolved'}
