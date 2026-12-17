"""Diagnostic-only collection and action deviations. Never supplies latency numbers."""
import argparse
import os
from pathlib import Path
import shutil
import traceback
import numpy as np
import torch
from protocol import (ROOT, EPS, states, read, dump, csv_write, sha, seal, verified, identity,
                      load_schedule, FRACTIONS)
from model_io import load_model, inputs, deviation
from runtime import ActionLoop, TraceCollector, adapt_infer


def similarity_metrics(residual):
    # Inputs [step,layer,batch,token,hidden]. Output [layer,anchor_step,target_step].
    x=residual.float().numpy().reshape(10,30,-1).transpose(1,0,2)
    shape=(30,10,10)
    result={k:np.empty(shape,dtype=np.float32) for k in ['cosine','relative_l1','relative_rmse',
        'absolute_l1','absolute_rmse','norm_ratio']}
    result['norms']=np.linalg.norm(x,axis=-1)
    result['low_norm']=result['norms']<EPS
    for l in range(30):
        a=x[l]; norms=result['norms'][l]
        cosine=(a@a.T)/np.maximum(norms[:,None]*norms[None,:],EPS*EPS)
        low=norms<EPS
        cosine[low[:,None]|low[None,:]]=0.
        cosine[low[:,None]&low[None,:]]=1.
        result['cosine'][l]=np.clip(cosine,-1,1)
        for anchor in range(10):
            delta=a[anchor]-a
            result['absolute_l1'][l,anchor]=np.abs(delta).mean(axis=-1)
            result['absolute_rmse'][l,anchor]=np.sqrt((delta**2).mean(axis=-1))
            result['relative_l1'][l,anchor]=np.abs(delta).sum(axis=-1)/np.maximum(np.abs(a).sum(axis=-1),EPS)
            result['relative_rmse'][l,anchor]=np.linalg.norm(delta,axis=-1)/np.maximum(norms,EPS)
            result['norm_ratio'][l,anchor]=norms[anchor]/np.maximum(norms,EPS)
    return result


def gate_split(attempt,split):
    if split!='calibration':
        assert verified(attempt/'schedules'), 'Seal schedules before held-out diagnostics'
    if split=='test':
        assert verified(attempt/'selection'), 'Freeze selection before opening test inputs'
        assert read(attempt/'selection'/'candidate.json')['candidate'] is not None


def state_folder(attempt,split,state):
    return attempt/'features'/split/f"state_{state['id']:03d}"


@torch.inference_mode()
def collect(attempt,split,diagnostics_from=None):
    gate_split(attempt,split)
    out=attempt/'features'/split; out.mkdir(parents=True,exist_ok=True)
    pending=[]
    for s in states(split):
        d=state_folder(attempt,split,s)
        if verified(d):
            continue
        if diagnostics_from is not None:
            source=state_folder(Path(diagnostics_from),split,s)
            receipt=verified(source)
            if receipt:
                assert receipt['state_id']==s['id'] and receipt['input_sha256']==s['observation_sha256']
                if d.exists():
                    assert not any(d.iterdir()),'Do not overwrite partial data during import'
                    d.rmdir()
                shutil.copytree(source,d)
                assert verified(d)
                continue
        pending.append(s)
    if not pending:
        return
    model,meta=load_model(out)
    dump(out/'runtime_config.json',meta)
    for s in pending:
        d=state_folder(attempt,split,s); d.mkdir(parents=True,exist_ok=True)
        kw=inputs(s)
        reference=model.infer_action(**kw)['action']
        collector=TraceCollector()
        loop=ActionLoop(model,observer=collector)
        infer=adapt_infer(model,loop)
        actual=infer(**kw)['action']
        check=deviation(actual,reference)
        assert check['finite'] and check['max_abs']==0,'Trace path changes original Full'
        trace=collector.finish()
        assert all(v.dtype==torch.bfloat16 and torch.isfinite(v).all() for v in trace.values())
        torch.save(trace,d/'trace.pt.tmp'); os.replace(d/'trace.pt.tmp',d/'trace.pt')
        arrays=similarity_metrics(trace['residual'])
        np.savez(d/'similarities.npz',**arrays)
        np.save(d/'action.npy',reference.numpy(),allow_pickle=False)
        dump(d/'metadata.json',dict(state=s,trace_vs_original=check,runtime=meta,
            trace_shape={k:list(v.shape) for k,v in trace.items()},
            relative_metrics='L1/L2 error divided by target residual norm, denominator floor1e-8'))
        seal(d,['trace.pt','similarities.npz','action.npy','metadata.json'],state_id=s['id'],split=split,
             input_sha256=s['observation_sha256'])
        print('COLLECTED',split,s['id'],flush=True)
        del trace,collector,loop,infer,kw
        model._audit_runner=None


def layer_deviations(trace,full,mask,state):
    rows=[]
    for t in range(10):
        for l in range(30):
            rec=dict(state_id=state['id'],task_index=state['task_index'],phase=state['rollout_phase'],
                     step=t,layer=l,skipped=bool(mask[t][l]))
            for key in ['input','output','residual']:
                a=trace[key][t,l].float(); b=full[key][t,l].float(); delta=a-b
                rec[key+'_rmse']=float(delta.square().mean().sqrt())
                rec[key+'_relative_l2']=float(delta.norm()/b.norm().clamp_min(EPS))
            rows.append(rec)
    return rows


@torch.inference_mode()
def evaluate(attempt,split):
    gate_split(attempt,split)
    assert split=='validation','Task/single comparisons are validation diagnostics only'
    root=attempt/'errors'/split; root.mkdir(parents=True,exist_ok=True)
    model,meta=load_model(root)
    dump(root/'runtime_config.json',meta)
    schedule_paths={(method,f):attempt/'schedules'/f'{method}_{f}.json'
                    for method in ['fixed','global','task','single'] for f in FRACTIONS}
    for s in states(split):
        base=state_folder(attempt,split,s); assert verified(base)
        ref=torch.from_numpy(np.load(base/'action.npy',allow_pickle=False))
        full=torch.load(base/'trace.pt',map_location='cpu',weights_only=True)
        kw=inputs(s)
        for (method,f),path in schedule_paths.items():
            d=root/f'{method}_{f}'/f"state_{s['id']:03d}"
            if verified(d):
                continue
            d.mkdir(parents=True,exist_ok=True)
            task=s['task_index'] if method in ['task','single'] else None
            mask,schedule_hash=load_schedule(path,task)
            observer=TraceCollector() if method in ['fixed','global'] else None
            loop=ActionLoop(model,mask=mask,observer=observer)
            infer=adapt_infer(model,loop)
            action=infer(**kw)['action']
            check=deviation(action,ref); assert check['finite']
            # Trace collection must not alter the actual numerical execution path.
            if observer is not None:
                trace=observer.finish()
                csv_write(d/'layer_deviations.csv',layer_deviations(trace,full,mask,s))
                del trace
            model._audit_runner=ActionLoop(model,mask=mask)
            repeat=infer(**kw)['action']
            assert torch.equal(repeat,action),'Tracing or cache state changed output'
            np.save(d/'action.npy',action.numpy(),allow_pickle=False)
            delta=action.float()-ref.float()
            record=dict(state_id=s['id'],task_index=s['task_index'],phase=s['rollout_phase'],
                method=method,fraction=f,schedule_sha256=schedule_hash,**check,
                per_dimension_rmse=delta.square().mean(0).sqrt().tolist(),
                per_dimension_mean_abs=delta.abs().mean(0).tolist(),
                per_dimension_max_abs=delta.abs().amax(0).tolist())
            dump(d/'error.json',record)
            names=['action.npy','error.json']+(['layer_deviations.csv'] if observer is not None else [])
            seal(d,names,state_id=s['id'],schedule_sha256=schedule_hash,input_sha256=s['observation_sha256'])
            model._audit_runner=None
            del loop,infer,observer
        print('EVALUATED',split,s['id'],flush=True)
    records=[read(root/f'{m}_{f}'/f"state_{s['id']:03d}"/'error.json')
             for m,f in schedule_paths for s in states(split)]
    dump(root/'errors.json',records)
    csv_write(root/'errors.csv',[{k:v for k,v in row.items() if not k.startswith('per_dimension')} for row in records])
    seal(root,['errors.json','errors.csv','runtime_config.json','CONFIG.yaml'],states=36,methods=12)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--enable-residual-acs-audit',action='store_true',required=True)
    p.add_argument('--phase',choices=['collect','evaluate'],required=True)
    p.add_argument('--attempt-dir',type=Path,required=True)
    p.add_argument('--split',choices=['calibration','validation','test'],required=True)
    p.add_argument('--diagnostics-from',type=Path)
    a=p.parse_args()
    try:
        if a.phase=='collect': collect(a.attempt_dir,a.split,a.diagnostics_from)
        else: evaluate(a.attempt_dir,a.split)
    except BaseException as e:
        dump(a.attempt_dir/f'FAILURE_{a.phase}_{a.split}.json',dict(error=repr(e),traceback=traceback.format_exc()))
        raise


if __name__=='__main__': main()
