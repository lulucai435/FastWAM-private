"""Read-only paired event analysis for six non-p1-only rescue scenes."""
from pathlib import Path
import hashlib
import json
import math

import numpy as np
from PIL import Image, ImageDraw
import imageio_ffmpeg

ROOT=Path(__file__).resolve().parent
AUDIT=ROOT.parent
SPECS=[
 dict(id='old_handover_s3',root='low97_rescue_20261112_v2',task='handover_block',low=0,high=10,
      frames=[0,16,48,80,128,176,208,240,264,280]),
 dict(id='old_mug_s8',root='low97_rescue_20261112_v2',task='hanging_mug',low=0,high=3,
      frames=[48,64,80,112,144,176,208,240,280,312]),
 dict(id='pilot_mug_s1',root='skill_stage_budget_20261117_v1',task='hanging_mug',low=3,high=4,
      frames=[24,56,72,128,208,224,272,288,296,304]),
 dict(id='far_handover_s1',root='stage_timing_shift_20261118_v1',task='handover_block',low=3,high=4,
      frames=[32,64,80,176,192,208,224,240,256,288]),
 dict(id='near_mug_s3',root='stage_timing_shift_20261118_v1',task='hanging_mug',low=9,high=10,
      frames=[16,56,72,128,200,208,216,240,288,312]),
 dict(id='switch_s0',root='new_task_rescue_search_20261119_v1',low_root='cross_task_budget_pilot_20261119_v1',
      task='turn_switch',low=0,high=0,frames=[32,40,48,56,64,72,77]),
]
DETAIL_FRAMES={
 'old_handover_s3':[48,52,56,60,64,68,72,76,80,88],
 'old_mug_s8':[224,232,240,248,256,264,272,280,288,304],
 'switch_s0':[72,74,76,77,78],
}


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def episode(root,task,index):return AUDIT/root/'runs'/task/'search'/'episodes'/f'{index:04d}.json'


def state(plan):
 s=plan.get('stage_observation')
 if s is None:return None
 if 'object' in s:
  obj=s['object'];roles=s['object_contact_roles'];target=s.get('target')
 else:
  key={'turn_switch':'switch'}[s['task']];obj=s['objects'][key];roles=obj['contact_roles'];target=None
 p=obj['pose']['p']
 return dict(object_p=p,object_q=obj['pose']['q'],roles=roles,
             target_p=None if target is None else target['pose']['p'],
             qpos=obj.get('articulation',{}).get('qpos'),
             robot={side:dict(tcp=s['robot'][side]['tcp_world_pose'],
                              gripper_command=s['robot'][side]['gripper_command']) for side in ['left','right']})


def first(condition,rows):
 return next((i+1 for i,s in enumerate(rows) if condition(s)),None)


def timeline(episode):
 rows=[state(p) for p in episode['plans']]
 if rows[0] is None:return None
 initial=rows[0]['object_p']
 events=dict(object_displacement_ge1mm=first(lambda s:math.dist(s['object_p'],initial)>=.001,rows),
             object_height_ge2cm=first(lambda s:s['object_p'][2]-initial[2]>=.02,rows),
             first_no_table_candidate=first(lambda s:'table' not in s['roles'],rows),
             first_target_candidate=first(lambda s:'target' in s['roles'],rows))
 for side in ('left','right'):
  events[f'first_{side}_gripper_candidate']=first(lambda s:side+'_gripper' in s['roles'],rows)
  events[f'first_{side}_command_below0p5']=first(lambda s:s['robot'][side]['gripper_command']<.5,rows)
  # Explicit release after a sampled closure, no assumption of stable grasp.
  closed=False; released=None
  for i,s in enumerate(rows):
   g=s['robot'][side]['gripper_command']
   if closed and g>.8:
    released=i+1;break
   if g<.2:closed=True
  events[f'first_{side}_command_reopen_above0p8_after_below0p2']=released
 return dict(events=events,states=[dict(plan_number1=i+1,command_frame=8*i,**s) for i,s in enumerate(rows)])


def compare(low,high):
 lt,ht=timeline(low),timeline(high)
 n=min(len(low['plans']),len(high['plans']))
 result=dict(first_action_sha_difference_plan1=next((i+1 for i in range(n) if low['plans'][i]['action_sha256']!=high['plans'][i]['action_sha256']),None),
             first_model_input_sha_difference_plan1=next((i+1 for i in range(n) if low['plans'][i]['input_sha256']!=high['plans'][i]['input_sha256']),None))
 if lt is None:return result,lt,ht
 rows=[]
 for a,b in zip(lt['states'],ht['states']):
  p=a['plan_number1'];keep=lambda rr:sorted(set(rr)&{'table','target','left_gripper','right_gripper'})
  dot=min(1,abs(float(np.dot(a['object_q'],b['object_q']))/(np.linalg.norm(a['object_q'])*np.linalg.norm(b['object_q']))))
  rows.append(dict(plan_number1=p,command_frame=8*(p-1),object_distance_m=math.dist(a['object_p'],b['object_p']),
                   object_orientation_difference_deg=math.degrees(2*math.acos(dot)),
                   contact_roles_differ=keep(a['roles'])!=keep(b['roles']),
                   low_roles=keep(a['roles']),high_roles=keep(b['roles']),
                   left_tcp_distance_m=math.dist(a['robot']['left']['tcp'][:3],b['robot']['left']['tcp'][:3]),
                   right_tcp_distance_m=math.dist(a['robot']['right']['tcp'][:3],b['robot']['right']['tcp'][:3]),
                   gripper_command_max_abs_difference=max(abs(a['robot'][s]['gripper_command']-b['robot'][s]['gripper_command']) for s in ['left','right'])))
 result['sampled_pair_differences']=rows
 for name,field,threshold in [('object_ge1mm','object_distance_m',.001),('object_ge1cm','object_distance_m',.01),
                              ('object_ge5cm','object_distance_m',.05),('orientation_ge1deg','object_orientation_difference_deg',1),
                              ('gripper_command_ge0p1','gripper_command_max_abs_difference',.1)]:
  result['first_'+name+'_plan1']=next((r['plan_number1'] for r in rows if r[field]>=threshold),None)
 result['first_contact_role_difference_plan1']=next((r['plan_number1'] for r in rows if r['contact_roles_differ']),None)
 return result,lt,ht


def frames(path,indices):
 reader=imageio_ffmpeg.read_frames(str(path),pix_fmt='rgb24')
 meta=next(reader); w,h=meta['size'];wanted=set(indices);images={}
 try:
  for i,raw in enumerate(reader):
   if i in wanted:images[i]=Image.frombytes('RGB',(w,h),raw)
   if i>=max(indices):break
 finally:reader.close()
 return meta,images


def sheet(label,low,high,indices):
 out=ROOT/'evidence'/'mid';out.mkdir(parents=True,exist_ok=True)
 ml,fl=frames(low['video_path'],indices);mh,fh=frames(high['video_path'],indices)
 for group in range(0,len(indices),5):
  selected=indices[group:group+5];W,H=384,288;labelh=28
  canvas=Image.new('RGB',(W*len(selected),(H+labelh)*2),'white');draw=ImageDraw.Draw(canvas)
  for row,(name,imgs) in enumerate([('fixed97',fl),('upgrade',fh)]):
   for col,frame in enumerate(selected):
    x,y=col*W,row*(H+labelh)
    draw.text((x+5,y+6),f'{name} frame{frame} plan{frame//8+1}',fill='black')
    if frame in imgs:canvas.paste(imgs[frame].resize((W,H)),(x,y+labelh))
  canvas.save(out/f'{label}_{group//5}.jpg',quality=92)
 return dict(low_meta=ml,high_meta=mh,frames_requested=indices,
             low_available=sorted(fl),high_available=sorted(fh),
             sheets=[str(out/f'{label}_{g//5}.jpg') for g in range(0,len(indices),5)])


def main():
 ROOT.mkdir(parents=True,exist_ok=True);results=[]
 for spec in SPECS:
  lp=episode(spec.get('low_root',spec['root']),spec['task'],spec['low']);hp=episode(spec['root'],spec['task'],spec['high'])
  low,high=read(lp),read(hp)
  assert not low['success'] and high['success']
  assert low['pair_sha256']==high['pair_sha256']
  assert all(p['budget']==97 for p in low['plans'])
  indices=[i for i,p in enumerate(high['plans']) if p['budget']==165]
  start=min(indices)
  for i in range(start):
   assert low['plans'][i]['input_sha256']==high['plans'][i]['input_sha256']
   assert low['plans'][i]['action_sha256']==high['plans'][i]['action_sha256']
  assert low['plans'][start]['input_sha256']==high['plans'][start]['input_sha256']
  differences,lt,ht=compare(low,high)
  r=dict(id=spec['id'],task=spec['task'],source_root=spec['root'],scene=low['canonical_scene_id'],seed=low['scene_seed'],
         upgrade_plans1=[i+1 for i in indices],low_path=str(lp),high_path=str(hp),low_sha256=sha(lp),high_sha256=sha(hp),
         low_video=low['video_path'],high_video=high['video_path'],
         low_endpoint={k:low[k] for k in ['success','steps','replans']},high_endpoint={k:high[k] for k in ['success','steps','replans']},
         pre_upgrade_state=None if lt is None else lt['states'][start],
         differences=differences,low_timeline=lt,high_timeline=ht,
         visual_evidence=sheet(spec['id'],low,high,spec['frames']))
  if spec['id'] in DETAIL_FRAMES:
   r['detail_visual_evidence']=sheet(spec['id']+'_detail',low,high,DETAIL_FRAMES[spec['id']])
  results.append(r)
  print(spec['id'], {k:v for k,v in differences.items() if not isinstance(v,list)},flush=True)
 (ROOT/'mid_events.json').write_text(json.dumps(dict(scope='Six representative non-p1-only rescue scenes; earliest historically found successful schedule retained',
     sampling='Physical state at pre-plan boundaries; video frame indices count action commands, not physical seconds',
     caveats=['contact roles are candidates, not force or stable grasp','threshold crossings are descriptive diagnostics','all interventions retrospective, not a predictive controller'],
     cases=results),ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
