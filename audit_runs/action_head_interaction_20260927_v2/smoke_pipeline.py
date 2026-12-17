import json,os,subprocess,sys,tempfile,pathlib,hashlib
import numpy as np
repo=pathlib.Path('/data/code/FastWAM')
here=repo/'audit_runs/action_head_interaction_20260927_v2'
inputs=json.loads((here/'frozen_v2/INPUTS.json').read_text())
root=pathlib.Path(tempfile.mkdtemp(prefix='head-v2-pipeline-',dir='/tmp'))
for d in ('records','per_state_descriptors','rgb','noise_probe'):(root/d).mkdir()
F=('video_mass','action_mass','video_mean_visible','action_mean_visible','joint_entropy','self','near','earlier','later','mean_index_distance','action_entropy','video_entropy','video_peak','camera0_mass','camera1_mass','camera0_fraction','camera1_fraction','camera0_x','camera0_y','camera0_dispersion','camera1_x','camera1_y','camera1_dispersion','y_video_norm','y_action_norm','y_combined_norm','y_video_norm_share','y_source_cosine','y_cancellation_ratio','c_video_norm','c_action_norm','c_combined_norm','projected_video_norm_share','source_cosine','cancellation_ratio')
p=np.full((10,30,24,32,130),1/130,np.float32)
q=np.full((10,30,24,32,len(F)),.1,np.float32)
for name,val in {'video_mass':98/130,'action_mass':32/130,'self':1/32,'near':4/32,'projected_video_norm_share':.6,'source_cosine':0,'cancellation_ratio':.8,'camera0_mass':49/130,'camera1_mass':49/130,'camera0_fraction':.5,'camera1_fraction':.5}.items():q[...,F.index(name)]=val
m=np.zeros((10,30,24,5),np.float32);m[...,0]=1/32;m[...,2]=32;m[...,4]=32
base=root/'per_state_descriptors/base.npz'
np.savez_compressed(base,p=p,query=q,matrix=m,incoming_index=np.zeros((10,30,24),np.int16),valid=np.ones((10,30,24,32,8),bool),visible=np.broadcast_to(np.array([98,32],np.int16),(10,30,24,32,2)),timesteps=np.arange(10,dtype=np.float32),action=np.zeros((32,7),np.float32))
digest=hashlib.sha256(base.read_bytes()).hexdigest()
for state in inputs['states']:
 sid=state['id'];stem=f'state{sid:04d}';path=root/'per_state_descriptors'/f'{stem}.npz';os.link(base,path)
 row={'state_id':sid,'file':str(path.relative_to(root)),'sha256':digest,'observer_equal_eager':True,'rng_unchanged':True,'duration_seconds':2.,'numerical_gates':{'probability_max':1e-7,'partition_max':1e-7,'camera_max':1e-7},'steps':10}
 (root/'records'/f'{sid:04d}.json').write_text(json.dumps(row))
np.save(root/'rgb/state0000.npy',np.zeros((224,448,3),np.uint8))
tasks=sorted(set(tuple(s['key'][:2]) for s in inputs['states']))
for task in tasks:
 group=sorted([s for s in inputs['states'] if tuple(s['key'][:2])==task and s['key'][2]==2],key=lambda s:s['key'][3]);sid=group[1]['id']
 for seed in (101,202,303):
  stem=f'state{sid:04d}_seed{seed}';path=root/'per_state_descriptors'/f'{stem}.npz';os.link(base,path)
  row={'state_id':sid,'seed':seed,'file':str(path.relative_to(root)),'sha256':digest,'observer_equal_eager':True,'rng_unchanged':True,'duration_seconds':2.,'numerical_gates':{'probability_max':1e-7,'partition_max':1e-7,'camera_max':1e-7},'steps':10}
  (root/'records'/f'{sid:04d}_seed{seed}.json').write_text(json.dumps(row))
  (root/'noise_probe'/f'state{sid:04d}_seed{seed}_reference.json').write_text(json.dumps({'duration_seconds':1.}))
selection={'all_selected':[[17,18],[17,14],[6,20],[6,11],[29,8],[29,11],[0,0],[0,1]],
 'new_metrics':[{'metric':'self_plus_near','winner':{'layer':0,'low':0,'high':1,'gap':0.}},
  {'metric':'incoming_top1_mass','winner':None},
  {'metric':'projected_share_minus_raw_mass','winner':None}]}
(root/'selection.json').write_text(json.dumps(selection))
(root/'RAW_COMPLETE.json').write_text(json.dumps({'diagnostic_calls':144}))
(root/'runtime.json').write_text(json.dumps({'diagnostic_calls':144,'plain_probe_reference_calls':36,'peak_allocated_bytes':1e9,'diagnostic_seconds_total':288.,'plain_reference_seconds_total':36.,'start_time':0,'end_time':7200}))
(root/'INDEPENDENT_REVIEW.json').write_text(json.dumps({'status':'pass','snapshots':144,'max_probability_error':1e-7,'max_descriptor_error':1e-7}))
print('SMOKE_ROOT',root,flush=True)
subprocess.run([sys.executable,str(here/'frozen_v2/analyze.py'),str(root)],check=True)
subprocess.run([sys.executable,str(here/'frozen_v2/report.py'),str(root)],check=True)
print('SMOKE_COMPLETE',len(list((root/'figures').glob('*.png'))),(root/'REPORT.md').stat().st_size,flush=True)
