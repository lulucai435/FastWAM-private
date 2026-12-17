"""Replay only causal inputs for actual WAM signals, then check recorded action.

Eager diagnostics are not deployment timing. The common33 prefix is already
contained in both frozen97/165 masks. Readout attention/head work is extra.
"""
import hashlib
import time
import traceback
from pathlib import Path
import numpy as np
import torch

from rescue_common import ROOT, SOURCE, read, write, sha
from model_io import load_model
from legacy_runtime import adapt_infer
from validation_runtime import ValidationSegments
from video_policy import PromptCache
from signal_runtime import SignalProbe, action_summary, action_projection
from runtime_features import world_signal, coarse_motion


class Capture:
    def __call__(self, *args):
        self.args = args
        return args[0]


def array(x):
    return x.detach().float().cpu().numpy().copy()


def load_inputs(rec):
    assert sha(rec['path']) == rec['sha256']
    with np.load(rec['path'], allow_pickle=False) as d:
        image, proprio = d['input_image'].copy(), d['proprio'].copy()
        prompt = str(d['prompt'].item())
        assert hashlib.sha256(image.tobytes()+proprio.tobytes()+prompt.encode()).hexdigest() == rec['input_sha256']
        kw = dict(prompt=prompt, input_image=torch.from_numpy(image).to('cuda', getattr(torch,rec['dtypes']['input_image'].split('.')[-1])),
                  proprio=torch.from_numpy(proprio).to('cuda',getattr(torch,rec['dtypes']['proprio'].split('.')[-1])),
                  seed=int(d['seed']), action_horizon=32, num_inference_steps=10,
                  sigma_shift=5., rand_device='cpu', tiled=False, compile_action_infer=False)
        return kw, proprio.reshape(-1), image, d['action'].copy()


def scalar_world(args, previous):
    values = []
    for layer in (2, 14, 29):
        w = args[4][layer].float()
        mask = args[5][..., :8, :w.shape[1]]
        visible = mask if mask.dtype == torch.bool else torch.isfinite(mask)
        visible = visible.reshape(-1, w.shape[1]).any(0)
        w = w[:, visible]
        rms = w.square().mean().sqrt()
        diff = (args[4][layer]-previous[layer]).float()[:,visible].square().mean().sqrt() if previous else rms*0
        values.extend((rms, diff, diff/rms.clamp_min(1e-8)))
    return torch.stack(values)


@torch.inference_mode()
def main():
    out = ROOT/'features'; out.mkdir(exist_ok=True)
    snapshot = read(ROOT/'SNAPSHOT.json')
    for p, h in snapshot['files'].items():
        assert sha(p) == h, p
    model, meta = load_model(out)
    model.encode_prompt = PromptCache(model.encode_prompt)
    # Eager feature collection avoids several minutes of compiling a short,
    # finite offline batch. Numeric replay gates quantify implementation drift.
    segments = ValidationSegments(model, compiled=False)
    capture = Capture(); infer = adapt_infer(model, capture); probe = SignalProbe(model)
    mask = next(a['mask'] for a in read(SOURCE/'SCHEDULES.json')['arms'] if a['calls']==97)
    suffix97 = segments.suffix(mask)
    write(out/'RUNTIME.json', dict(**meta, mode='eager offline features',
          decision_prefix_calls=33, additional_readout_compute=True, deployment_timing=False,
          snapshot_sha256=sha(ROOT/'SNAPSHOT.json')))
    rows = read(ROOT/'STATES.json')['rows']; started=time.monotonic(); receipts={}
    for index, row in enumerate(rows):
        target=out/row['state_id'];target.mkdir(exist_ok=True)
        done=target/'COMPLETE.json'
        if done.exists():
            receipt=read(done)
            assert sha(target/'FEATURES.npz')==receipt['features_sha256']
            receipts[str(done)]=sha(done);continue
        probe.reset(); prior_world=None; prior_v=None; old_proprio=None; old_image=None
        if row['previous']:
            kw, old_proprio, old_image, _ = load_inputs(row['previous'])
            infer(**kw); old_args=capture.args; old_state=segments.main_prefix(*old_args)
            chosen=torch.tensor(row['previous_action'],device='cuda',dtype=torch.float32).unsqueeze(0)
            probe.commit(old_state, old_args, chosen)
            prior_world=world_signal(old_args[3],old_args[4]).clone()
            prior_v={layer:old_args[4][layer].clone() for layer in (2,14,29)}
            del old_args, old_state
        kw, proprio, image, reference = load_inputs(row['current'])
        infer(**kw);args=capture.args;state=segments.main_prefix(*args)
        torch.cuda.synchronize(); start=time.perf_counter()
        sig=probe(state,args);valid=sig.pop('history_valid')
        assert valid == (row['previous'] is not None)
        projected_world=world_signal(args[3],args[4])
        raw_world=scalar_world(args,prior_v)
        cap=state[7];q,k,v=cap[4:7];gate=cap[8]
        from fastwam.models.wan22.mot import flash_attention
        now=flash_attention(q=q.contiguous(),k=torch.cat((args[3][2],k),1).contiguous(),
                            v=torch.cat((args[4][2],v),1).contiguous(),num_heads=model.mot.num_heads,
                            ctx_mask=args[5][...,:8,:].contiguous())
        alone=flash_attention(q=q.contiguous(),k=k.contiguous(),v=v.contiguous(),
                              num_heads=model.mot.num_heads,ctx_mask=cap[10].contiguous())
        sigma=args[6][1].float()/float(model.infer_action_scheduler.num_train_timesteps)
        _,reliance=action_projection(now.float()-alone.float(),gate,probe.ow,probe.hw,sigma)
        visibility=args[5][...,:8,:args[4][2].shape[1]]
        visibility=visibility if visibility.dtype==torch.bool else torch.isfinite(visibility)
        visibility=visibility.reshape(-1,visibility.shape[-1]).any(0)
        prefix19,motion8,_,_=segments.control_features(state[8],args[4][2],visibility)
        same=probe(state,args,use_current_as_history=True)
        assert torch.count_nonzero(same['temporal_action_tokens'])==0
        data={k:array(v) for k,v in sig.items()}
        data.update(world_reliance=array(action_summary(reliance)),world_raw=array(raw_world),
                    world_embedding=array(projected_world),
                    world_embedding_delta=array(projected_world-prior_world) if prior_world is not None else np.zeros(960,np.float32),
                    prefix19=array(prefix19),motion8=array(motion8),proprio=proprio,
                    time_history=np.array([float(row['index']==0),np.log1p(row['index']),float(valid),row['previous_budget']/165.],np.float32))
        if valid:
            previous=torch.tensor(row['previous_action'],dtype=torch.float32).unsqueeze(0)
            previous_motion=array(coarse_motion(previous))
            dp=proprio-old_proprio
            pix=np.sqrt(np.mean((image-old_image)**2,axis=(0,1)))
            vision=np.array([float(pix.mean()),float(np.quantile(pix,.95)),float(np.mean(pix>.05))],np.float32)
        else:
            previous_motion=np.zeros(8,np.float32);dp=np.zeros(14,np.float32);vision=np.zeros(3,np.float32)
        data.update(previous_motion=previous_motion,proprio_delta=dp,visual_change=vision)
        # A measurable world-change / robot-state-change ratio, not a physical
        # contact detector or a predicted-world error.
        robot_move=float(np.sqrt(np.mean(dp**2)))
        data['world_action_ratio']=np.asarray([data['world_raw'][i]/(robot_move+.01) for i in (1,4,7)],np.float32)
        assert all(np.isfinite(v).all() for v in data.values())
        torch.cuda.synchronize(); feature_ms=(time.perf_counter()-start)*1000
        temp=target/'FEATURES.tmp'
        with temp.open('wb') as f:np.savez_compressed(f,**data)
        temp.replace(target/'FEATURES.npz')
        write(target/'FEATURES_SAVED.json',dict(state_id=row['state_id'],history_valid=valid,
              features_sha256=sha(target/'FEATURES.npz'),saved_before_current_suffix=True,
              identical_world_temporal_zero=True,offline_readout_wall_ms=feature_ms))
        action=array(suffix97(state[:7],*args[1:])[0])
        error=action-reference
        rmse=float(np.sqrt(np.mean(error**2)));maximum=float(np.max(np.abs(error)))
        assert rmse<=.02 and maximum<=.25, (row['state_id'],rmse,maximum)
        write(done,dict(state_id=row['state_id'],features_sha256=sha(target/'FEATURES.npz'),
             snapshot_sha256=sha(ROOT/'SNAPSHOT.json'),replay_rmse=rmse,replay_max_abs=maximum,
             exact_replay=bool(np.array_equal(action,reference)),eager_numeric_gate=True))
        receipts[str(done)]=sha(done)
        write(ROOT/'jobs/PROGRESS.json',dict(completed=index+1,total=len(rows),state=row['state_id'],elapsed_s=round(time.monotonic()-started)))
        print('FEATURE_STATE',index+1,len(rows),row['state_id'],'gate_rmse',rmse,flush=True)
    write(out/'COMPLETE.json',dict(states=len(rows),receipts=receipts,snapshot_sha256=sha(ROOT/'SNAPSHOT.json')))


if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(ROOT/'jobs/FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
