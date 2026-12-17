"""Independent finite lane collectors, with durable same-input counterfactuals."""
import argparse
import time
import numpy as np
import torch
from experiment import *
from signals import Observer,SignalLoop,Capture,world_signal,action_signal,sensitivity_delta

def array(t):return t.detach().float().cpu().numpy().copy()
def timed_signal(fn):
    torch.cuda.synchronize();t=time.perf_counter();value=fn();torch.cuda.synchronize()
    return value,(time.perf_counter()-t)*1000

@torch.inference_mode()
def main(lane,group,calibrate=False):
    from model_io import load_model,inputs
    from runtime import ActionLoop,adapt_infer
    from video_policy import PromptCache
    rows=records(lane,group)
    if group=='test':assert checked(ROOT/'fit'/lane)
    if calibrate:
        assert lane=='sensitivity' and group=='development'
        selected=[]
        for task in sorted({s['task_index'] for s in rows}):
            ss=[s for s in rows if s['split']=='train' and s['task_index']==task]
            selected.extend([ss[0],ss[len(ss)//2],ss[-1]])
        rows=selected
    base=ROOT/'calibration' if calibrate else ROOT/'collected'/lane/group
    base.mkdir(parents=True,exist_ok=True)
    pending=[s for s in rows if not checked(base/f'{s["id"]:05d}')]
    if not pending:
        if calibrate:finish_calibration(base,rows)
        return
    model,meta=load_model(base);model.encode_prompt=PromptCache(model.encode_prompt)
    dump(base/'RUNTIME.json',dict(**meta,diagnostic_only=True,sr_measured=False))
    banks={scheme:schedule_bank(scheme) for scheme in ('normal','early2','midpoint')}
    gated=set()
    for s in pending:
        out=base/f'{s["id"]:05d}';out.mkdir(exist_ok=True)
        kw=inputs(s);capture=Capture(model)
        reference=adapt_infer(model,capture)(**kw)['action'].float().numpy().copy();args=capture.args
        result={};gates=[]
        if s['episode_index'] not in gated:
            native=model.infer_action(**kw)['action'].float().numpy()
            np.testing.assert_array_equal(reference,native)
            gates.append('Captured original upstream/native Full action exact')
        if calibrate:
            obs=Observer();full=SignalLoop(model,banks['normal'][0].tolist(),obs)(*args)
            np.testing.assert_array_equal(array(full)[0],reference)
            gains=[];denominators=[]
            for layer in range(3):
                hidden=obs.entries[1,layer][0]
                for channel_group in range(8):
                    delta,indices=sensitivity_delta(hidden,channel_group,20261028+layer*8+channel_group)
                    outputs=[];actual=[]
                    for sign in (1,-1):
                        intervention=Observer(patch=dict(layer=layer,delta=delta,sign=sign))
                        value=SignalLoop(model,banks['normal'][0].tolist(),intervention)(*args)
                        assert intervention.patch_calls==1
                        outputs.append(value[0,:8].float());actual.append(intervention.actual_delta[...,indices])
                    denom=(actual[0]-actual[1]).square().mean().sqrt()
                    assert denom>0 and torch.isfinite(denom),'Perturbation vanished under BF16'
                    gains.append(float((outputs[0]-outputs[1]).square().mean().sqrt()/denom))
                    denominators.append(float(denom))
            result.update(gains=np.array(gains).reshape(3,8),actual_central_input_rms=np.array(denominators).reshape(3,8))
        else:
            schemes=('normal','early2','midpoint') if lane=='action' else ('normal',)
            for scheme in schemes:
                actions=[];prefix=None;probe=None;drift=None
                for j,b in enumerate(BUDGETS):
                    ob=Observer(pair=(3,4) if scheme=='midpoint' else (0,1))
                    loop=SignalLoop(model,banks[scheme][j].tolist(),ob)
                    value=loop(*args);a=array(value)[0]
                    (p,d),signal_ms=timed_signal(ob.features)
                    f=array(action_signal(loop.clean)) if scheme=='early2' else array(p)
                    if j==0:prefix=f;probe=array(p);drift=array(d)
                    else:np.testing.assert_array_equal(f,prefix)
                    if s['episode_index'] not in gated:
                        plain=ActionLoop(model,mask=banks[scheme][j].tolist())(*args)
                        np.testing.assert_array_equal(a,array(plain)[0])
                    actions.append(a)
                result[f'{scheme}_actions']=np.stack(actions)
                result[f'{scheme}_features']=prefix
                result[f'{scheme}_probe19']=probe
                result[f'{scheme}_drift']=drift
                result[f'{scheme}_feature_ms']=np.array(signal_ms)
            np.testing.assert_array_equal(result['normal_actions'][0],reference)
            if lane=='world':
                v,ms=timed_signal(lambda:world_signal(args[3],args[4]));result.update(world=array(v),world_feature_ms=np.array(ms))
            if lane=='action':
                # Include action-space statistic overhead; kept separate from full-step cost.
                _,ms=timed_signal(lambda:action_signal(loop.clean));result['action_stat_ms']=np.array(ms)
            with np.load(s['file']) as inp:result['proprio']=inp['proprio'].reshape(-1).copy()
            result['reference']=reference
        assert all(np.isfinite(v).all() for v in result.values())
        save_npz(out/'arrays.npz',**result)
        dump(out/'STATE.json',dict(input=s,gates=gates,calibration=calibrate))
        seal(out,['arrays.npz','STATE.json'],input_sha256=s['observation_sha256'])
        gated.add(s['episode_index'])
        progress=dict(stage='calibrate' if calibrate else 'collect',group=group,state=s['id'],total=len(rows),task=s['task_index'])
        dump(ROOT/'jobs'/lane/'PROGRESS.json',progress);print('PROGRESS',progress,flush=True)
    if calibrate:finish_calibration(base,rows)

def finish_calibration(base,rows):
    if checked(base):return
    gains=[];receipts={}
    for s in rows:
        p=base/f'{s["id"]:05d}';assert checked(p)
        assert read(p/'COMPLETE.json')['input_sha256']==s['observation_sha256']
        receipts[str(p/'COMPLETE.json')]=sha(p/'COMPLETE.json')
        with np.load(p/'arrays.npz') as a:gains.append(a['gains'])
    dump(base/'GAINS.json',dict(median=np.median(gains,axis=0).tolist(),train_state_ids=[s['id'] for s in rows],test_used=False,state_receipts=receipts))
    seal(base,['GAINS.json','RUNTIME.json'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('lane',choices=LANES);p.add_argument('group');p.add_argument('--calibrate',action='store_true');a=p.parse_args();main(a.lane,a.group,a.calibrate)
