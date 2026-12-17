"""Collect v2 current-video information-interaction audit on frozen LIBERO states."""
from __future__ import annotations
import argparse,hashlib,json,os,time,shutil
from pathlib import Path
import numpy as np
import torch
from observer import FIELDS,MATRIX_FIELDS,VALID_FIELDS,observe

ROOT=Path(__file__).resolve().parent
AUDIT=ROOT.parent.parent if ROOT.name.startswith('frozen_v2') else ROOT.parent
V1=AUDIT/'action_video_heads_20260926_v1'
SOURCE=AUDIT/'future_prior_e12_pilot_20260921_v1/source_v2'
ASSETS=AUDIT/'fixed_n_closed_loop_20260917_assets'
OLD_HEADS=((17,18),(17,14),(6,20),(6,11),(29,8),(29,11))
SNAP_SEED=270927
NORM_THRESHOLD=1e-8

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def save(path,x):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 t=path.with_suffix(path.suffix+'.tmp')
 t.write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda a:a.item() if isinstance(a,np.generic) else a.tolist())+'\n')
 os.replace(t,path)
def archive(path,**data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 t=path.with_suffix('.tmp.npz');np.savez_compressed(t,**data);os.replace(t,path)

def verify_frozen():
 manifest=read(ROOT/'MANIFEST.json')
 for r in manifest['files']:assert sha(ROOT/r['path'])==r['sha256'],r['path']
 v1=read(V1/'results_v1/INPUTS.json')
 assert v1==read(ROOT/'INPUTS.json')
 assert len(v1['states'])==108 and len({tuple(s['key'][:2]) for s in v1['states']})==12
 assert len({tuple(s['key'][:3]) for s in v1['states']})==36
 assert all(sha(s['file'])==s['observation_sha256'] for s in v1['states'])
 profile=read(V1/'results_v1/PROFILE_COMPLETE.json')
 assert len(profile['states'])==108
 for row in profile['states']:
  assert row['id'] in range(108) and row['key']==v1['states'][row['id']]['key']
  assert sha(V1/'results_v1'/row['file'])==row['sha256'],row['file']
 source=read(SOURCE/'SOURCE_MANIFEST.json')
 assert hashlib.sha256(json.dumps(source['files'],sort_keys=True).encode()).hexdigest()=='c73d737887edf870752086a491479cb6c477a85afc0a2710eacdeeab79ed12bb'
 for r in source['files']:assert sha(SOURCE/r['path'])==r['sha256']
 return v1

def selected_snapshot_heads(layers,heads):
 assert layers==30 and heads==24
 pool=sorted(set((l,h) for l in range(layers) for h in range(heads))-set(OLD_HEADS))
 rng=np.random.default_rng(SNAP_SEED)
 extra=sorted(pool[int(i)] for i in rng.choice(len(pool),size=6,replace=False))
 result={}
 for l,h in (*OLD_HEADS,*extra):result.setdefault(l,[]).append(h)
 return dict(original=[list(x) for x in OLD_HEADS],random_seed=SNAP_SEED,additional=[list(x) for x in extra],by_layer=result)

def forbid(*a,**kw):raise RuntimeError('Environment execution forbidden')


def selection(records,states,fields,out):
 """Discovery-only, state-equal extrema with deterministic tie order."""
 names={n:i for i,n in enumerate(fields)};d=[]
 for state in states:
  if state['phase']!='discovery':continue
  row=records[state['id']]
  with np.load(out/row['file'],allow_pickle=False) as a:
   q=a['query'].astype(np.float64);m=a['matrix'].astype(np.float64)
   valid=a['valid'];action_mass=q[...,names['action_mass']]
   metrics=[(q[...,names['self']]+q[...,names['near']],(action_mass>=.05)&valid[...,1]),
            (m[...,0],None),
            (q[...,names['projected_video_norm_share']]-q[...,names['video_mass']],valid[...,6])]
   d.append((state,metrics,action_mass,valid))
 assert len(d)==36
 result=[];reject_counts=[]
 for which,name in enumerate(('self_plus_near','incoming_top1_mass','projected_share_minus_raw_mass')):
  mean=np.full((30,24),np.nan);coverage=np.zeros((30,24));eligible=np.zeros((30,24),bool)
  for l in range(30):
   for h in range(24):
    perstate=[];valid_record=0;total_records=0
    for state,metrics,amask,vmask in d:
     item,selector=metrics[which]
     if which<2:
      qeligible=amask[:,l,h]>=.05;valid_record+=int(qeligible.sum());total_records+=qeligible.size
     else:
      v=vmask[:,l,h,:,6];valid_record+=int(v.sum());total_records+=v.size
     if which==1:
      values=item[:,l,h];values=values[np.isfinite(values)]
     else:
      values=item[:,l,h];v=selector[:,l,h];values=values[v&np.isfinite(values)]
     if len(values):perstate.append(float(values.mean()))
    coverage[l,h]=valid_record/total_records
    if coverage[l,h]>=.8 and len(perstate)==len(d):
     eligible[l,h]=True;mean[l,h]=float(np.mean(perstate))
  candidates=[]
  for l in range(30):
   hs=np.flatnonzero(eligible[l])
   for lo in hs:
    for hi in hs:
     if lo==hi:continue
     gap=mean[l,hi]-mean[l,lo]
     if gap>=0:candidates.append((float(gap),l,int(lo),int(hi)))
  candidates.sort(key=lambda a:(-a[0],a[1],a[2],a[3]))
  winner=candidates[0] if candidates else None
  result.append(dict(metric=name,winner=dict(gap=winner[0],layer=winner[1],low=winner[2],high=winner[3]) if winner else None,
    qualifying_heads=int(eligible.sum()),candidate_pairs=len(candidates),
    coverage_min=float(coverage.min()),coverage_max=float(coverage.max()),
    mean_by_layer_head=np.where(np.isfinite(mean),mean,None).tolist(),coverage_by_layer_head=coverage.tolist(),
    eligible_by_layer_head=eligible.tolist(),exclusion='coverage<0.8 or insufficient valid state records'))
 selected=sorted(set(OLD_HEADS)|{(r['winner']['layer'],h) for r in result if r['winner'] for h in (r['winner']['low'],r['winner']['high'])})
 return dict(rule='Discovery episode0 only; state-equal valid means; max eligible same-layer gap; ties ascending layer,low,high',
             original_heads=[list(p) for p in OLD_HEADS],new_metrics=result,all_selected=[list(p) for p in selected])

@torch.no_grad()
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
 out=args.output;assert not out.exists(),out
 catalog=verify_frozen()
 from validate_future_prior_probe import CHECKPOINT_SHA256,STATS_SHA256,PRETRAINED_ASSETS
 ckpt=ASSETS/'libero_uncond_2cam224.pt';stats=ASSETS/'libero_uncond_2cam224_dataset_stats.json'
 assert sha(ckpt)==CHECKPOINT_SHA256 and sha(stats)==STATS_SHA256
 for name,digest in PRETRAINED_ASSETS.items():assert sha(ASSETS/name)==digest
 import eval_libero_single as evaluator
 evaluator.get_libero_env=evaluator.run_single_episode=forbid
 from hydra import compose,initialize_config_dir
 from hydra.utils import instantiate
 from omegaconf import OmegaConf
 assert torch.cuda.is_available() and torch.cuda.device_count()==1
 torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False
 disk_free=shutil.disk_usage(out.parent).free
 assert disk_free>=25*2**30,f'Insufficient output free space: {disk_free} bytes'
 out.mkdir(parents=True);(out/'per_state_descriptors').mkdir();(out/'verification_tensors').mkdir();(out/'noise_probe').mkdir();(out/'rgb').mkdir()
 shutil.copyfile(ROOT/'PROTOCOL.md',out/'PROTOCOL.md')
 save(out/'manifest.json',dict(input_sha256=sha(ROOT/'INPUTS.json'),protocol_sha256=sha(ROOT/'PROTOCOL.md'),harness_sha256=sha(ROOT/'MANIFEST.json'),
   v1_report_sha256=sha(V1/'REPORT.md'),v1_results_manifest_sha256=sha(V1/'results_v1/RAW_COMPLETE.json'),
   source_manifest_sha256=sha(SOURCE/'SOURCE_MANIFEST.json'),source_base_commit=read(SOURCE/'SOURCE_MANIFEST.json')['base_commit'],
   checkpoint_sha256=CHECKPOINT_SHA256,stats_sha256=STATS_SHA256,
   cohort_rule=catalog['rule'],sampling='frozen saved noise; 10 steps; 32 positions',max_expected_diagnostic_calls=144))
 with initialize_config_dir(config_dir=str(SOURCE/'configs'),version_base=None):
  cfg=compose(config_name='sim_libero',overrides=['task=libero_uncond_2cam224_1e-4',f'ckpt={ckpt}',
   f'EVALUATION.dataset_stats_path={stats}',f'EVALUATION.output_dir={out}',
   'EVALUATION.num_inference_steps=10','EVALUATION.sigma_shift=5.0',
   'EVALUATION.visualize_future_video=false','AUDIT.enabled=false','FUTURE_PRIOR.enabled=false'])
 OmegaConf.save(cfg,out/'config.yaml',resolve=True)
 evaluator.set_global_seed(42,get_worker_init_fn=False)
 model=instantiate(cfg.model,model_dtype=torch.bfloat16,device='cuda')
 evaluator._load_model_checkpoint(model,str(ckpt));model=model.to('cuda').eval()
 processor=instantiate(cfg.data.train.processor).eval()
 processor.set_normalizer_from_stats(evaluator.load_dataset_stats_from_json(str(stats)))
 l,h,d=model.mot.num_layers,model.mot.num_heads,model.mot.attn_head_dim
 assert (l,h,d,model.action_expert.hidden_dim)==(30,24,128,1024)
 assert all(block.self_attn.o.weight.shape==(1024,3072) for block in model.action_expert.blocks)
 assert int(processor.num_output_cameras)==2 and cfg.data.train.get('concat_multi_camera','horizontal')=='horizontal'
 camera_meta=processor.shape_meta['images'];assert [tuple(m['shape']) for m in camera_meta]==[(3,224,224),(3,224,224)]
 assert tuple(map(int,cfg.data.train.video_size))==(224,448)
 assert tuple(model.video_expert.patch_size)[1:]==(2,2)
 snapshot=selected_snapshot_heads(l,h)
 save(out/'snapshot_selection.json',snapshot)
 runtime=dict(layers=l,heads=h,head_dim=d,action_hidden=model.action_expert.hidden_dim,attention_width=h*d,
   gpu=torch.cuda.get_device_name(0),gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
   disk_free_at_start_bytes=disk_free,torch=torch.__version__,cuda=torch.version.cuda,dtype=str(model.torch_dtype),
   tf32=False,mask_source='actual mot flash_attention arg',scale=1/(d**.5),additive_bias=None,
   observer_precision='FP32 softmax; FP64 weighted-V/projected components; BF16 original SDPA',
   camera_order=['image','wrist_image'],image_concat='horizontal',image_size=[224,448],patch_size=list(model.video_expert.patch_size),
   query_fields=list(FIELDS),matrix_fields=list(MATRIX_FIELDS),valid_fields=list(VALID_FIELDS),
   all_env_steps=0,training_steps=0,diagnostic_calls=0,plain_probe_reference_calls=0,
   action_nfe_diagnostic=0,action_nfe_references=0,start_time=time.time(),peak_allocated_bytes=0)
 runtime['diagnostic_seconds_total']=0.;runtime['plain_reference_seconds_total']=0.
 save(out/'runtime.json',runtime)
 grid_config=dict(cameras=2,orientation='horizontal')
 states=catalog['states'];byid={s['id']:s for s in states}
 suite_order=sorted({s['key'][0] for s in states})
 gate=[min((s for s in states if s['key'][0]==suite and s['key'][2]==0),
   key=lambda s:(s['key'][1],s['key'][3])) for suite in suite_order]
 discovery=[s for s in states if s['phase']=='discovery' and s not in gate]
 validation=[s for s in states if s['phase']=='validation']
 assert len(gate)==4 and len(discovery)==32 and len(validation)==72
 raw_records={}
 def make_inputs(state):
  assert sha(state['file'])==state['observation_sha256']
  with np.load(state['file'],allow_pickle=False) as data:
   images={k.removeprefix('image_'):data[k].copy() for k in data.files if k.startswith('image_')}
   proprio=torch.from_numpy(data['normalized_proprio'].copy())
  assert set(images)=={'image','wrist_image'}
  rgb=np.concatenate([evaluator._center_crop_resize(images[c],width=224,height=224) for c in ('image','wrist_image')],axis=1)
  input_image=evaluator._images_to_model_input(images,cfg,processor,448,224,'cuda',model.torch_dtype)
  independent=torch.tensor(rgb).permute(2,0,1).unsqueeze(0).to(device='cuda',dtype=model.torch_dtype)*(2./255.)-1.
  assert torch.equal(independent,input_image)
  # Concatenated RGB seam is x224. After VAE x8 then Conv3d spatial patch x2,
  # seam is latent x14 and token x7. Flatten is source's (f h w) row-major.
  assert input_image.shape==(1,3,224,448) and tuple(model.video_expert.patch_size[1:])==(2,2)
  return dict(prompt=evaluator.DEFAULT_PROMPT.format(task=state['instruction']),input_image=input_image,
     proprio=proprio,action_horizon=32,num_inference_steps=10,sigma_shift=5.,seed=None,
     initial_noise=torch.tensor(state['expected']['initial_noise'],dtype=torch.float32),rand_device='cpu',tiled=False,
     return_sampling_metadata=True,compile_action_infer=False),rgb
 def rng():return (torch.get_rng_state().clone(),[x.clone() for x in torch.cuda.get_rng_state_all()])
 def same_rng(a,b):return torch.equal(a[0],b[0]) and len(a[1])==len(b[1]) and all(torch.equal(x,y) for x,y in zip(a[1],b[1]))
 def collect(state,noise=None,seed=None,phase='main',plain_reference=None):
  kw,rgb=make_inputs(state)
  if seed is not None:
   assert noise is not None and noise.shape==(1,32,7) and noise.dtype==torch.float32
   kw['initial_noise']=noise
  expected=state['expected'];expected_noise=np.asarray(noise[0].numpy() if noise is not None else expected['initial_noise'],dtype=np.float32)
  ref=plain_reference
  if ref is None:
   with np.load(V1/'results_v1/states'/f"{state['id']:04d}.npz",allow_pickle=False) as data:ref=data['eager'].copy()
  if seed is not None:
   before=rng();reference_start=time.perf_counter();a=model.infer_action(**kw)
   torch.cuda.synchronize();reference_duration=time.perf_counter()-reference_start;after=rng()
   assert same_rng(before,after),'Plain eager reference changed RNG'
   assert a['sampling']['actual_nfe']==10
   assert np.array_equal(a['sampling']['timesteps'].cpu().float().numpy(),
      np.asarray(expected['timesteps'],dtype=np.float32))
   assert np.array_equal(a['sampling']['initial_noise'].cpu().float().numpy().ravel(),expected_noise.ravel())
   ref=a['action'].detach().cpu().float().numpy().copy()
   runtime['plain_probe_reference_calls']+=1;runtime['action_nfe_references']+=a['sampling']['actual_nfe']
   runtime['plain_reference_seconds_total']+=reference_duration
   save(out/'noise_probe'/f"state{state['id']:04d}_seed{seed}_reference.json",dict(state_id=state['id'],seed=seed,
     action=ref.tolist(),schedule=a['sampling']['timesteps'].cpu().numpy().tolist(),
     duration_seconds=reference_duration,rng_unchanged=True))
  capture=state['id'] in [s['id'] for s in gate] and seed is None
  before=rng();start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
  with observe(model,grid_config,validation_heads=snapshot['by_layer'] if capture else None) as trace:
   result=model.infer_action(**kw)
  torch.cuda.synchronize();duration=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated()
  after=rng();assert same_rng(before,after),'Observer changed RNG'
  action=result['action'].detach().cpu().float().numpy().copy()
  assert np.array_equal(action,ref),'Observer changed plain eager action'
  sample=result['sampling'];assert sample['actual_nfe']==10 and sample['start_sigma']==1.
  for name in ('initial_noise','initial_flow_state','timesteps','deltas'):
   value=sample[name].detach().cpu().float().numpy()
   target=expected_noise if name in ('initial_noise','initial_flow_state') else np.asarray(expected[name],dtype=np.float32)
   assert np.array_equal(value.ravel(),target.ravel()),name
  assert trace['grid'] is not None and len(trace['steps'])==10 and len(trace['p'])==10*l
  assert all(tuple(row.shape)==(h,32,130) for row in trace['p'])
  assert all(tuple(row.shape)==(h,32,len(FIELDS)) for row in trace['query'])
  grid=trace['grid']
  # Actual row-major grid alternates 7-token camera segments on every row.
  assert grid['camera'].tolist()==([0]*7+[1]*7)*7
  assert np.array_equal(grid['x'],np.tile((np.arange(7)+.5)/7,14))
  assert grid['height']==7 and grid['width']==14 and len(trace['samples'])==(36 if capture else 0)
  if state['id'] not in raw_records and seed is None:
   np.save(out/'rgb'/f"state{state['id']:04d}.npy",rgb,allow_pickle=False)
  path=out/'per_state_descriptors'/(f"state{state['id']:04d}"+('' if seed is None else f'_seed{seed}')+'.npz')
  archive(path,p=np.stack(trace['p']).reshape(10,l,h,32,130),query=np.stack(trace['query']).reshape(10,l,h,32,len(FIELDS)),
    matrix=np.stack(trace['matrix']).reshape(10,l,h,len(MATRIX_FIELDS)),
    incoming_index=np.stack(trace['incoming_index']).reshape(10,l,h),
    valid=np.stack(trace['valid']).reshape(10,l,h,32,len(VALID_FIELDS)),
    visible=np.stack(trace['visible']).reshape(10,l,h,32,2),
    timesteps=np.asarray(trace['steps'],dtype=np.float32),action=action)
  sample_rows=[]
  for row in trace['samples']:
   sample_path=out/'verification_tensors'/f"state{state['id']:04d}_step{row['step']}_L{row['layer']}_H{row['head']}.npz"
   archive(sample_path,**row)
   sample_rows.append(dict(step=row['step'],layer=row['layer'],head=row['head'],file=str(sample_path.relative_to(out)),sha256=sha(sample_path)))
  v1_eager_sha=sha(V1/'results_v1/states'/f"{state['id']:04d}.npz") if seed is None else None
  r=dict(state_id=state['id'],key=state['key'],seed=seed,phase=phase,file=str(path.relative_to(out)),sha256=sha(path),
   v1_eager_archive_sha256=v1_eager_sha,noise_sha256=hashlib.sha256(expected_noise.tobytes()).hexdigest(),
   observer_equal_eager=True,rng_unchanged=True,steps=10,duration_seconds=duration,peak_gpu_allocated_bytes=peak,
   numerical_gates={k:max(row[k] for row in trace['gates']) for k in trace['gates'][0]},snapshots=sample_rows,
   schedule_timesteps=np.asarray(sample['timesteps'].cpu(),dtype=np.float32).tolist(),
   rgb_sha256=sha(out/'rgb'/f"state{state['id']:04d}.npy") if seed is None else sha(out/'rgb'/f"state{state['id']:04d}.npy"))
  runtime['diagnostic_calls']+=1;runtime['action_nfe_diagnostic']+=10
  runtime['diagnostic_seconds_total']+=duration
  runtime['peak_allocated_bytes']=max(runtime['peak_allocated_bytes'],peak)
  save(out/'runtime.json',runtime)
  save(out/'records'/(f"{state['id']:04d}"+('' if seed is None else f'_seed{seed}')+'.json'),r)
  print('HEAD_V2',phase,state['key'],'seed',seed,'seconds',round(duration,3),'gates',r['numerical_gates'],flush=True)
  del trace,result
  return r
 # Fixed preflight records are part of the final discovery cohort.
 for s in gate:raw_records[s['id']]=collect(s,phase='preflight')
 save(out/'PREFLIGHT_COMPLETE.json',dict(states=[r['state_id'] for r in raw_records.values()],
   numerical_gates={k:max(r['numerical_gates'][k] for r in raw_records.values()) for k in next(iter(raw_records.values()))['numerical_gates']},
   all_observer_equal_eager=True,peak_gpu_allocated_bytes=runtime['peak_allocated_bytes'],
   snapshot_count=sum(len(r['snapshots']) for r in raw_records.values())))
 for s in discovery:raw_records[s['id']]=collect(s,phase='discovery')
 assert len(raw_records)==36
 result_selection=selection(raw_records,states,FIELDS,out);save(out/'selection.json',result_selection)
 for s in validation:raw_records[s['id']]=collect(s,phase='validation')
 assert len(raw_records)==108
 save(out/'MAIN_COMPLETE.json',dict(states=[raw_records[i] for i in sorted(raw_records)],diagnostic_calls=108))
 for task in sorted({tuple(s['key'][:2]) for s in states}):
  # Source planning-state indices vary; use the middle of the three selected states.
  group=sorted([s for s in states if tuple(s['key'][:2])==task and s['key'][2]==2],key=lambda s:s['key'][3])
  middle=group[1]
  for seed in (101,202,303):
   gen=torch.Generator(device='cpu').manual_seed(seed)
   noise=torch.randn((1,32,7),generator=gen,device='cpu',dtype=torch.float32)
   noise_path=out/'noise_probe'/f"state{middle['id']:04d}_seed{seed}_noise.npy"
   np.save(noise_path,noise[0].numpy(),allow_pickle=False)
   row=collect(middle,noise=noise,seed=seed,phase='noise_probe')
   save(out/'noise_probe'/f"state{middle['id']:04d}_seed{seed}_metadata.json",dict(record=row,noise_file=str(noise_path.relative_to(out)),noise_file_sha256=sha(noise_path)))
 assert runtime['diagnostic_calls']==144 and runtime['plain_probe_reference_calls']==36
 runtime['end_time']=time.time();save(out/'runtime.json',runtime)
 save(out/'RAW_COMPLETE.json',dict(main_states=108,noise_calls=36,diagnostic_calls=144,
   action_nfe_diagnostic=1440,plain_probe_reference_calls=36,snapshot_tensors=144,
   runtime_sha256=sha(out/'runtime.json')))

if __name__=='__main__':main()
