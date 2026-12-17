"""Motus BAC-style ACS pilot. Episode- and task-separated calibration/evaluation."""
import contextlib
import json
import statistics
import sys
import time
from types import MethodType
from pathlib import Path
import numpy as np
import torch
from job_support import ROOT, read, dump, sha
from cache_runtime import Cache, Collector, KINDS, action_only_inference
from bac_schedule import optimal_updates

BASE = ROOT.parent / 'next_wam_20261022_v1'


def load_policy(out):
    for path, digest in read(BASE/'assets/READY.json')['files'].items():
        assert sha(path) == digest, path
    from deploy_policy import MotusPolicy
    from models.motus import Motus
    def strict_load(self, path, strict=True):
        ckpt = torch.load(Path(path)/'mp_rank_00_model_states.pt', map_location='cpu',
                          mmap=True, weights_only=False)
        status = self.load_state_dict(ckpt['module'], strict=True)
        dump(out/'checkpoint_load.json', dict(missing=list(status.missing_keys),
                                              unexpected=list(status.unexpected_keys), strict=True))
        return {}
    Motus.load_checkpoint = strict_load
    policy = MotusPolicy(checkpoint_path=str(BASE/'assets/motus'),
        config_path=str(BASE/'motus_source/inference/robotwin/Motus/utils/robotwin.yml'),
        wan_path=str(BASE/'assets/wan'), vlm_path=str(BASE/'assets/qwen'), device='cuda',
        log_dir=str(out/'visualization'), task_name='bac_profile')
    policy._save_frame_grid = lambda *args, **kwargs: None
    assert policy.model.config.num_layers == 30
    assert policy.model.config.action_chunk_size == 16
    assert policy.config_dict['model']['inference']['num_inference_timesteps'] == 10
    dump(out/'runtime.json', dict(config=vars(policy.model.config), torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0), source_commit='88f6fe30c62af033874b0a2e48ad1cbdaf12cfdf',
        scope='Offline action deviation and latency, not SR; eager inference; no BUA',
        calibration_states=24, evaluation_states=36, calibration_tasks=list(range(8)),
        unseen_evaluation_tasks=list(range(8,12)), repeats=3,
        joint_similarity='Arithmetic mean of video/action/understanding branch cosine matrices',
        residual='Actual gated additive branch before residual addition, cached per input',
        decode_modes=['native_decode','no_decode'], optional_image_writes=False))
    return policy


def schedules(sim):
    plans = {}
    for scope, kinds in [('video',(1,2)), ('joint',(0,)), ('combined',(0,1,2))]:
        for count, mode in [(7,'acs'), (5,'acs'), (5,'uniform')]:
            mask = np.zeros((10,30,3), dtype=bool)
            for l in range(30):
                for k in kinds:
                    steps = optimal_updates(sim[l,k], count) if mode=='acs' else [0,2,4,6,8]
                    mask[:,l,k] = True
                    mask[steps,l,k] = False
            assert not mask[0].any()
            assert mask.sum() == (10-count)*30*len(kinds)
            plans[f'{scope}_{mode}_m{count}'] = dict(mask=mask.tolist(), updates=count,
                skip_fraction_per_target=(10-count)/10, skip_calls_by_kind=mask.sum(axis=(0,1)).tolist(),
                scope=scope, scheduler=mode, bua=False)
    return plans


def deviation(actual, expected):
    if not np.isfinite(actual).all():
        return dict(finite=False, rmse=None, relative_l2=None, max_abs=None)
    delta = actual.astype(np.float64)-expected.astype(np.float64)
    return dict(finite=True, rmse=float(np.sqrt(np.mean(delta**2))),
                relative_l2=float(np.linalg.norm(delta)/max(np.linalg.norm(expected),1e-12)),
                max_abs=float(np.abs(delta).max()))


@torch.inference_mode()
def main(out):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    policy = load_policy(out)
    model = policy.model
    native_infer = model.inference_step
    no_decode_fn, no_decode_source = action_only_inference(type(model).inference_step)
    no_decode_infer = MethodType(no_decode_fn, model)
    (out/'action_only_inference.py').write_text(no_decode_source+'\n')
    native_decode = model.video_model.decode_video
    def capture_decode(latents):
        model._last_video_latent = latents.detach()
        return native_decode(latents)
    model.video_model.decode_video = capture_decode
    records = read(ROOT/'INPUTS.json')
    inputs = {}
    for r in records:
        assert sha(r['file']) == r['sha256']
        with np.load(r['file'], allow_pickle=False) as z:
            inputs[r['id']] = (str(z['instruction'].item()),
                torch.from_numpy(z['image'].copy()).cuda(), torch.from_numpy(z['raw_state'].copy()).cuda())

    def prepare(sid):
        instruction, frame, state = inputs[sid]
        torch.manual_seed(20261022+sid)
        torch.cuda.manual_seed_all(20261022+sid)
        policy.set_instruction(instruction)
        policy.obs_cache.clear()
        policy.action_cache.clear()
        policy.obs_cache.append(frame)
        policy.current_state = state

    def run(sid, cache=None):
        prepare(sid)
        torch.cuda.synchronize()
        start = time.perf_counter()
        if cache is not None: cache.begin()
        actions = policy.get_action()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter()-start)*1000
        if cache is not None:cache.verify()
        latent = model._last_video_latent[:,:,1:].detach().float().cpu().numpy().copy()
        assert actions.shape == (16,14)
        return actions.copy(), latent, elapsed

    # Calibrate only on 8 tasks, one separate episode per task, early/middle/late states.
    model.inference_step = no_decode_infer
    sims, branch_sims, checks = [], [], []
    for r in records:
        if r['split'] != 'calibration': continue
        sid = r['id']
        ref, latent_ref, _ = run(sid)
        observer = Collector()
        with Cache(model.video_module, observer=observer) as cache:
            actual, latent, _ = run(sid, cache)
        assert np.array_equal(ref, actual), ('fresh action differs', sid)
        assert np.array_equal(latent_ref, latent), ('fresh latent differs', sid)
        sim, branch = observer.statistics()
        sims.append(sim);branch_sims.append(branch)
        checks.append(dict(state_id=sid, fresh_action_exact=True, fresh_latent_exact=True))
        print('CALIBRATION_COMPLETE', sid, flush=True)
    assert len(sims)==24
    plans = schedules(np.mean(sims, axis=0))
    dump(out/'schedules.json', plans)
    dump(out/'calibration_checks.json', checks)
    np.savez(out/'calibration_statistics.npz', similarities=np.stack(sims),
             joint_branch_similarities=np.stack(branch_sims),
             ids=np.array([r['id'] for r in records if r['split']=='calibration']))
    # Freeze all schedules before accessing any evaluation outputs.
    dump(out/'SCHEDULES_FROZEN.json', dict(sha256=sha(out/'schedules.json'),
         calibration_ids=[r['id'] for r in records if r['split']=='calibration'], evaluation_used=False))
    del sims, branch_sims, observer
    torch.cuda.empty_cache()
    evaluation = [r for r in records if r['split']=='evaluation']
    refs, latent_refs, decode_checks = {}, {}, []
    known = ROOT.parent/'motus_sourcebuild_20261022_v1/jobs/motus/attempts/8f03024d-6c9a-4641-8b17-4a5b893ac816/actions.npz'
    with np.load(known) as z: previous = {int(k):z[k].copy() for k in z.files}
    for r in evaluation:
        sid=r['id']
        model.inference_step=native_infer
        a,v,_=run(sid)
        assert np.isfinite(a).all() and np.isfinite(v).all()
        if sid in previous:assert np.array_equal(a,previous[sid]), ('original profile differs',sid)
        refs[sid],latent_refs[sid]=a,v
        model.inference_step=no_decode_infer
        b,u,_=run(sid)
        assert np.array_equal(a,b) and np.array_equal(v,u), ('decode removal changes output',sid)
        decode_checks.append(dict(state_id=sid, action_exact=True, latent_exact=True))
    dump(out/'decode_checks.json',decode_checks)
    np.savez(out/'reference_actions.npz',**{str(k):v for k,v in refs.items()})
    np.savez(out/'reference_latents.npz',**{str(k):v for k,v in latent_refs.items()})
    variants = {'native':None, 'fresh_hook':Cache(model.video_module)}
    variants.update({name:Cache(model.video_module,np.array(p['mask'])) for name,p in plans.items()})
    rows, first, saved_actions = [], {}, {}
    with (out/'measurements.jsonl').open('w',buffering=1) as log:
        for decode_mode in ['native_decode','no_decode']:
            model.inference_step = native_infer if decode_mode=='native_decode' else no_decode_infer
            # Warm every path before timed measurements; compilation is not used.
            for name,cache in variants.items():
                with cache if cache is not None else contextlib.nullcontext(): run(evaluation[0]['id'],cache)
            for repeat in range(3):
                for r in evaluation:
                    sid=r['id']; names=list(variants);shift=(sid+repeat)%len(names)
                    for name in names[shift:]+names[:shift]:
                        cache=variants[name]
                        with cache if cache is not None else contextlib.nullcontext(): a,v,ms=run(sid,cache)
                        if name in ('native','fresh_hook'):
                            assert np.array_equal(a,refs[sid]) and np.array_equal(v,latent_refs[sid]), (name,sid)
                        key=(decode_mode,name,sid)
                        if repeat==0:
                            first[key]=a.copy()
                            if decode_mode=='no_decode':saved_actions[f'{name}_{sid}']=a.copy()
                        elif np.isfinite(a).all() and np.isfinite(first[key]).all():
                            assert np.allclose(a,first[key],rtol=0,atol=1e-5),('nondeterminism/cache leak',key)
                        row=dict(state_id=sid,task_index=r['task_index'],generalization=r['generalization'],
                            phase=r['phase'],method=name,decode_mode=decode_mode,repeat=repeat,wall_ms=ms,
                            action=deviation(a,refs[sid]),video_latent=deviation(v,latent_refs[sid]),
                            skip_calls_by_kind=cache.skips.tolist() if cache is not None else [0,0,0])
                        rows.append(row);log.write(json.dumps(row,allow_nan=False)+'\n')
                    print('EVALUATED',decode_mode,repeat,sid,flush=True)
    np.savez(out/'candidate_actions.npz',**saved_actions)
    summary=[]
    for mode in ['native_decode','no_decode']:
        for group in ['all','seen_task','unseen_task']:
            native=[r['wall_ms'] for r in rows if r['method']=='native' and r['decode_mode']==mode
                    and (group=='all' or r['generalization']==group)]
            for name in variants:
                selected=[r for r in rows if r['method']==name and r['decode_mode']==mode
                          and (group=='all' or r['generalization']==group)]
                valid=[r for r in selected if r['action']['finite'] and r['video_latent']['finite']]
                summary.append(dict(method=name,decode_mode=mode,group=group,samples=len(selected),
                    invalid_samples=len(selected)-len(valid),wall_mean_ms=statistics.mean(r['wall_ms'] for r in selected),
                    speedup_vs_native_same_decode=statistics.mean(native)/statistics.mean(r['wall_ms'] for r in selected),
                    mean_action_rmse=statistics.mean(r['action']['rmse'] for r in valid) if valid else None,
                    max_action_abs=max((r['action']['max_abs'] for r in valid),default=None),
                    mean_video_latent_relative_l2=statistics.mean(r['video_latent']['relative_l2'] for r in valid) if valid else None))
    dump(out/'summary.json',summary)
    assert len(rows)==2*3*36*len(variants)
    files=['runtime.json','checkpoint_load.json','flash_preflight.json','extension_environment.json','calibration_statistics.npz','schedules.json',
           'calibration_checks.json','SCHEDULES_FROZEN.json','decode_checks.json','reference_actions.npz',
           'reference_latents.npz','candidate_actions.npz','measurements.jsonl','summary.json','action_only_inference.py']
    dump(out/'COMPLETE.json',dict(files={n:sha(out/n) for n in files},measurements=len(rows),
         expected_measurements=2*3*36*len(variants),sr_measured=False,bua=False))
    print('MOTUS_BAC_COMPLETE',len(rows),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]))
