"""Short experiment: measure new cache/budget probes on all causal paired states."""
import time
import traceback
from pathlib import Path
import numpy as np
import torch

from rescue_common import ROOT,read,write,sha
from legacy_features import load_inputs,array,scalar_world,Capture
from model_io import load_model
from legacy_runtime import adapt_infer
from validation_runtime import ValidationSegments
from video_policy import PromptCache
from signal_runtime import SignalProbe,action_summary,action_projection
from runtime_features import world_signal,coarse_motion
from budget_probe import BudgetProbe


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:np.savez_compressed(f,**data)
    temp.replace(path)


@torch.inference_mode()
def main():
    rows=read(ROOT/'STATES.json')['rows'];out=ROOT/'features';out.mkdir(exist_ok=True)
    model,meta=load_model(out);model.encode_prompt=PromptCache(model.encode_prompt)
    segments=ValidationSegments(model,compiled=False)
    capture=Capture();infer=adapt_infer(model,capture);legacy=SignalProbe(model)
    schedules={a['calls']:a for a in read(ROOT/'SCHEDULES.json')['arms']}
    new=BudgetProbe(model,schedules=schedules)
    suffix={b:segments.suffix(schedules[b]['mask']) for b in (97,165)}
    write(out/'RUNTIME.json',dict(**meta,budget_probe_metadata=new.metadata,
          scope='New candidate discovery; eager offline; diagnostics not deployment speed'))
    started=time.monotonic();receipts={}
    for index,row in enumerate(rows):
        folder=out/row['state_id'];folder.mkdir(exist_ok=True)
        legacy.reset();previous_v=None;previous_world=None;previous=None
        old_proprio=None;old_image=None
        if row['previous']:
            kw,old_proprio,old_image,_=load_inputs(row['previous'])
            infer(**kw);pa=capture.args;ps=segments.main_prefix(*pa)
            previous=torch.tensor(row['previous_action'],device='cuda',dtype=torch.float32).unsqueeze(0)
            legacy.commit(ps,pa,previous)
            previous_v={l:pa[4][l].clone() for l in (2,14,29)}
            previous_world=world_signal(pa[3],pa[4]).clone()
            del pa,ps
        kw,proprio,image,reference=load_inputs(row['current'])
        infer(**kw);args=capture.args;state=segments.main_prefix(*args)
        torch.cuda.synchronize();begin=time.perf_counter()
        tensors=new(state,args,previous_action=previous)
        assert all(torch.is_tensor(v) and torch.isfinite(v).all() for v in tensors.values())
        data={f'budget_{k}':array(v) for k,v in tensors.items()}
        torch.cuda.synchronize();probe_ms=(time.perf_counter()-begin)*1000
        # Baselines and old world signals are collected in the same replay,
        # not fitted into the definition of the new candidate probes.
        sig=legacy(state,args);valid=sig.pop('history_valid')
        assert valid==(row['previous'] is not None)
        data.update({k:array(v) for k,v in sig.items()})
        raw_world=scalar_world(args,previous_v);embedding=world_signal(args[3],args[4])
        cap=state[7];q,k,v=cap[4:7]
        from fastwam.models.wan22.mot import flash_attention
        joint=flash_attention(q=q.contiguous(),k=torch.cat((args[3][2],k),1).contiguous(),
                  v=torch.cat((args[4][2],v),1).contiguous(),num_heads=model.mot.num_heads,ctx_mask=args[5][...,:8,:].contiguous())
        alone=flash_attention(q=q.contiguous(),k=k.contiguous(),v=v.contiguous(),num_heads=model.mot.num_heads,ctx_mask=cap[10].contiguous())
        sigma=args[6][1].float()/float(model.infer_action_scheduler.num_train_timesteps)
        _,reliance=action_projection(joint.float()-alone.float(),cap[8],legacy.ow,legacy.hw,sigma)
        visible=args[5][...,:8,:args[4][2].shape[1]]
        visible=visible if visible.dtype==torch.bool else torch.isfinite(visible)
        visible=visible.reshape(-1,visible.shape[-1]).any(0)
        prefix19,motion8,_,_=segments.control_features(state[8],args[4][2],visible)
        dp=proprio-old_proprio if valid else np.zeros(14,np.float32)
        pixel=np.sqrt(np.mean((image-old_image)**2,axis=(0,1))) if valid else None
        vision=np.array([pixel.mean(),np.quantile(pixel,.95),np.mean(pixel>.05)],np.float32) if valid else np.zeros(3,np.float32)
        data.update(proprio=proprio,proprio_delta=dp,visual_change=vision,
             previous_motion=array(coarse_motion(previous)) if valid else np.zeros(8,np.float32),
             world_reliance=array(action_summary(reliance)),world_raw=array(raw_world),
             world_embedding=array(embedding),world_embedding_delta=array(embedding-previous_world) if valid else np.zeros(960,np.float32),
             prefix19=array(prefix19),motion8=array(motion8),
             time_history=np.array([row['index']==0,np.log1p(row['index']),valid,row['previous_budget']/165.],np.float32))
        robot_move=float(np.sqrt(np.mean(dp**2)))
        data['world_action_ratio']=np.array([data['world_raw'][i]/(robot_move+.01) for i in (1,4,7)],np.float32)
        assert all(np.isfinite(v).all() for v in data.values())
        save(folder/'FEATURES.npz',data)
        write(folder/'FEATURES_SAVED.json',dict(state_id=row['state_id'],features_sha256=sha(folder/'FEATURES.npz'),
              saved_before_current_suffix=True,history_valid=valid,offline_probe_wall_ms=probe_ms,
              fresh_block_calls_before_probe=33,probe_metadata=new.metadata))
        # These full actions are diagnostic oracles only, never online features.
        actions={b:array(suffix[b](state[:7],*args[1:])[0]) for b in (97,165)}
        err=actions[97]-reference;rmse=float(np.sqrt(np.mean(err**2)));maximum=float(np.abs(err).max())
        assert rmse<=.02 and maximum<=.25,(row['state_id'],rmse,maximum)
        save(folder/'DIAGNOSTIC.npz',dict(action97=actions[97],action165=actions[165],recorded_action97=reference))
        write(folder/'COMPLETE.json',dict(state_id=row['state_id'],snapshot_sha256=sha(ROOT/'SNAPSHOT.json'),
              features_sha256=sha(folder/'FEATURES.npz'),diagnostic_sha256=sha(folder/'DIAGNOSTIC.npz'),
              replay_rmse=rmse,replay_max_abs=maximum,diagnostic_nominal_calls=33+(97-33)+(165-33),
              eager_numeric_gate=True,exact_replay=bool(np.array_equal(actions[97],reference))))
        receipts[str(folder/'COMPLETE.json')]=sha(folder/'COMPLETE.json')
        write(ROOT/'jobs/PROGRESS.json',dict(completed=index+1,total=len(rows),state=row['state_id'],elapsed_s=round(time.monotonic()-started)))
        print('NEW_SIGNAL_STATE',index+1,len(rows),row['state_id'],'probe_ms',round(probe_ms,3),flush=True)
    write(out/'COMPLETE.json',dict(states=len(rows),receipts=receipts,snapshot_sha256=sha(ROOT/'SNAPSHOT.json')))


if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(ROOT/'jobs/FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
