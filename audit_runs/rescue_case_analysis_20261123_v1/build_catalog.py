"""Descriptive rescue catalog only: no classifier, fitted threshold, or selection."""
from pathlib import Path
import json,hashlib,csv,importlib.util
from collections import defaultdict
ROOT=Path(__file__).resolve().parent;A=ROOT.parent

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
old=read(A/'all_rescue_mechanisms_20261120_v1/CATALOG.json');trials={};pins={};conflicts=[]
def pin(p):p=Path(p);pins[str(p)]=sha(p);return read(p)
def add(lowpath,highpath,source,expected_low=None,expected_high=None):
 low,high=pin(lowpath),pin(highpath)
 if expected_low:assert sha(lowpath)==expected_low
 if expected_high:assert sha(highpath)==expected_high
 assert low['pair_sha256']==high['pair_sha256'] and low['task']==high['task']
 assert all(p.get('layer_calls',p.get('budget'))==97 for p in low['plans'])
 inds=[i for i,p in enumerate(high['plans']) if p.get('layer_calls',p.get('budget'))==165]
 assert inds and all(p.get('layer_calls',p.get('budget')) in (97,165) for p in high['plans'])
 start=inds[0];assert start<len(low['plans'])
 fullprefix=True
 for i in range(start+1):
  lp,hp=low['plans'][i],high['plans'][i]
  if 'input_sha256' in lp and 'input_sha256' in hp:assert lp['input_sha256']==hp['input_sha256']
  else:fullprefix=False
  if i<start:assert lp['action_sha256']==hp['action_sha256']
 scene=high.get('canonical_scene_id',high['episode_id']);key=high['task']+':'+high['pair_sha256'];k=(key,tuple(inds))
 row=dict(scene_key=key,task=high['task'],scene=scene,seed=high['scene_seed'],plans1=[i+1 for i in inds],low_success=low['success'],high_success=high['success'],outcome='rescued' if not low['success'] and high['success'] else 'regressed' if low['success'] and not high['success'] else 'unchanged',source=source,low_path=str(lowpath),high_path=str(highpath),low_sha256=sha(lowpath),high_sha256=sha(highpath),low_video=low['video_path'],high_video=high['video_path'],low_steps=low['steps'],high_steps=high['steps'],high_replans=len(high['plans']),mean_calls=sum(p.get('layer_calls',p.get('budget')) for p in high['plans'])/len(high['plans']),matched_inputs_and_prefix_available=fullprefix,low_action_vectors_available='action' in low['plans'][start],duplicates=[])
 if k in trials:
  prior=trials[k]
  if (prior['low_success'],prior['high_success'])!=(row['low_success'],row['high_success']):conflicts.append([prior,row])
  prior['duplicates'].append(dict(source=source,low_path=str(lowpath),high_path=str(highpath),outcome=row['outcome']))
 else:trials[k]=row
for r in pin(A/'all_rescue_mechanisms_20261120_v1/ALL_INTERVENTIONS.json'):
 add(r['control_path'],r['intervention_path'],r['source_root'],r['control_sha256'],r['intervention_sha256'])
cohort=pin(A/'plan1_value_discovery_20261122_v2/COHORT.json')['rows'];originalkeys={r['scene_key'] for r in cohort}
for r in cohort:
 if r['upgrade_source']:add(r['source97']['path'],r['upgrade_source']['path'],'first_plan_original120',r['source97']['sha256'],r['upgrade_source']['sha256'])
for folder in ['first_plan_rescue_supplement_20261120_v1','mug_similarity_rescue_20261122_v1','mug_similarity_onset_20261122_v1','mug_fixed_p12_14_20261122_v1']:
 for p in sorted((A/folder/'runs').glob('*/search/episodes/[0-9][0-9][0-9][0-9].json')):
  h=read(p)
  if not any(q.get('budget')==165 for q in h['plans']):continue
  c=h['case'];src=c.get('source_baseline',c.get('source_control'))
  assert src
  add(src['path'],p,folder,src['sha256'])
assert not conflicts,conflicts
rescues=defaultdict(list)
for v in trials.values():
 if v['outcome']=='rescued':rescues[v['scene_key']].append(v)
oldkeys=[r['scene_key'] for r in old['rescues']];keys=oldkeys+sorted(set(rescues)-set(oldkeys))
# Stable old representative windows; append newly discovered unique initial conditions.
rows=[]
for i,key in enumerate(keys):
 choices=rescues[key]
 if key in oldkeys:
  orig=old['rescues'][oldkeys.index(key)]['representative'];plans=[j+1 for j in orig['high_indices0']]
  rep=next(x for x in choices if x['plans1']==plans)
 else:rep=min(choices,key=lambda x:(len(x['plans1']),x['plans1'],x['high_path']))
 first=trials.get((key,(0,)))
 windows=[x for x in trials.values() if x['scene_key']==key]
 rows.append(dict(id=f'R{i+1:02d}',scene_key=key,task=rep['task'],scene=rep['scene'],seed=rep['seed'],original120=key in originalkeys,representative=rep,successful_windows=sorted([x['plans1'] for x in choices],key=lambda v:(len(v),v)),first_plan_outcome=None if first is None else first['outcome'],tested_windows=len(windows),successful_window_count=len(choices)))
summary=dict(unique_rescued_scenes=len(rows),tasks=len(set(r['task'] for r in rows)),original120_rescued_scenes=sum(r['original120'] for r in rows),extra_scenes=sum(not r['original120'] for r in rows),first_plan_rescued_scenes=sum(r['first_plan_outcome']=='rescued' for r in rows),deduplicated_interventions=len(trials),classifier_training=False,threshold_fitting=False,new_rollouts=0,limitations='Outcome-selected mechanism cases; source batches differ; same scene multiple windows are not independent. Does not estimate deployed SR.')
write(ROOT/'CATALOG.json',dict(summary=summary,rows=rows));write(ROOT/'ALL_INTERVENTIONS.json',list(trials.values()));write(ROOT/'SOURCE_PINS.json',pins)
flat=[]
for r in rows:
 p=r['representative'];flat.append(dict(id=r['id'],task=r['task'],scene=r['scene'],seed=r['seed'],original120=r['original120'],source=p['source'],representative_plans1=str(p['plans1']),all_successful_windows=str(r['successful_windows']),first_plan_outcome=r['first_plan_outcome'],low_steps=p['low_steps'],high_steps=p['high_steps'],mean_calls=p['mean_calls'],low_video=p['low_video'],high_video=p['high_video'],low_path=p['low_path'],high_path=p['high_path']))
with (ROOT/'CATALOG.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=flat[0]);w.writeheader();w.writerows(flat)
# Use only actual saved paired action vectors. Never substitute eager diagnostics for compiled actions.
spec=importlib.util.spec_from_file_location('geometry',A/'all_rescue_mechanisms_20261120_v1/action_geometry.py');g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
metrics=[]
for r in rows:
 p=r['representative'];lo,hi=read(p['low_path']),read(p['high_path']);start=p['plans1'][0]-1
 for v in [lo,hi]:assert sha(v['video_path'])==v['video_sha256']
 if p['low_action_vectors_available'] and p['matched_inputs_and_prefix_available']:
  m=g.metrics(lo['plans'][start],hi['plans'][start]);metrics.append(dict(id=r['id'],available=True,first_upgrade_metrics=m,trajectory=g.trajectory_command_summary(lo,hi,start)))
 else:metrics.append(dict(id=r['id'],available=False,reason='Historical97 action vectors or input hashes unavailable; no cross-backend substitution.'))
write(ROOT/'ACTION_METRICS.json',metrics)
print(json.dumps(summary,ensure_ascii=False))
for r in rows:print(r['id'],r['task'],r['scene'],r['original120'],r['successful_windows'],'first',r['first_plan_outcome'])
