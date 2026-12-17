import json,shutil,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent/'mug_similarity_rescue_20261122_v1'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
assert not (ROOT/'MANIFEST.json').exists()
assert read(OLD/'jobs/COMPLETE.json')['status']=='complete'
for name in ['budget_router.py','scene_state.py','sr_adapter.py','runtime_env.sh','worker.sh','launch_local.py']:
 t=(OLD/name).read_text().replace(str(OLD),str(ROOT)).replace('local_single_gpu_mug_similarity_rescue','local_single_gpu_mug_similarity_onset')
 if name=='sr_adapter.py':
  t=t.replace('load_episode, source_control)', 'load_episode, source_control, load_baseline)')
  t=t.replace("load_episode(task, 'search', c['control_indices'][0])",'load_baseline(c)')
 (ROOT/name).write_text(t)
script=ROOT/'robotwin_root/script';script.mkdir(parents=True,exist_ok=True)
for name in ['eval_policy.py','test_render.py']:shutil.copy2(OLD/'robotwin_root/script'/name,script/name)
for name in ['assets','description','envs','policy','task_config']:
 p=ROOT/'robotwin_root'/name
 if not p.exists():p.symlink_to((OLD/'robotwin_root'/name).resolve(),target_is_directory=True)
shutil.copy2(OLD/'SCHEDULES.json',ROOT/'SCHEDULES.json')
raw=read(OLD/'scan/ALL_PLANS.json');valleys=read(OLD/'SELECTION.json')['selections'];controls=read(OLD/'CASES.json')['tasks']['hanging_mug']
prior=read(OLD/'SELECTED_CASES.json')['tasks']['hanging_mug'];lookup={(c['scene_id'],c['start'],c['width']):c for c in prior}
from selection import select_onset
all_cases=[];selections=[]
for c,v in zip(controls,valleys):
 assert c['scene_id']==v['scene']
 arr=np.array([r['mean_cosine'] for r in sorted([r for r in raw if r['scene']==c['scene_id']],key=lambda r:r['plan'])])
 chosen=select_onset(arr,v['valley_plan1']);selections.append(dict(scene=c['scene_id'],**chosen))
 p=ROOT/'pairs/hanging_mug'/f"{c['scene_id']:04d}.json";p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(c['pair_path'],p)
 bpath=OLD/'runs/hanging_mug/search/episodes'/f"{c['case_id']:04d}.json"
 for name,start,width in chosen['windows']:
  new=dict(c);new.pop('budget',None)
  new.update(case_id=len(all_cases),phase='interventions',kind='window',arm='window165',name=name,start=start,width=width,window_plan_numbers1=list(range(start+1,start+width+1)),pair_path=str(p),source_baseline=dict(path=str(bpath),sha256=sha(bpath)),execution='new')
  if (c['scene_id'],start,width) in lookup:
   prior_c=lookup[c['scene_id'],start,width];ip=OLD/'runs/hanging_mug/search/episodes'/f"{prior_c['case_id']:04d}.json"
   new.update(execution='reused',source_intervention=dict(path=str(ip),sha256=sha(ip)))
  all_cases.append(new)
assert len(all_cases)==24
write(ROOT/'CASES.json',dict(tasks={'hanging_mug':all_cases}))
write(ROOT/'SELECTION.json',dict(source_curves=str(OLD/'scan/ALL_PLANS.json'),source_sha256=sha(OLD/'scan/ALL_PLANS.json'),selections=selections))
write(ROOT/'PROTOCOL.json',dict(experiment=ROOT.name,tasks=['hanging_mug'],phases=['interventions'],task_seed_starts={'hanging_mug':all_cases[0]['scene_seed']},
 selection=dict(lookback=12,peak='maximum within12plans before previously selected valley; exclude first2plans',onset='first subsequent plan at least0.005 below that peak',stable='latest window fully before onset; mean>=onset+0.005, range<=0.015, maximum absolute adjacent change<=0.006; window length equals onset-through-valley duration; no fallback if absent',
 budgets='165 in window,97 elsewhere',arms=['onset_single','onset_three','onset_through_valley','stable_single','stable_three','stable_duration_matched']),
 retrospective=True,interpretation='Offline mechanism experiment; onset backtracking and duration use future baseline valley, not an online gate. Thresholds fixed before these new outcomes; earlier valley results already known.',
 compare='Compare within each scene, equal high-plan counts; reference completed prior valley and ordinary windows',stopping='Run all declared cases; reuse identical old windows; no outcome-based changes',maximum_rollouts=24,new_rollouts=sum(c['execution']=='new' for c in all_cases),reused_rollouts=sum(c['execution']=='reused' for c in all_cases)))
for name in ['jobs','results','cache']:(ROOT/name).mkdir(exist_ok=True)
print(json.dumps(dict(selection=selections,new=sum(c['execution']=='new' for c in all_cases)),ensure_ascii=False,indent=2))
