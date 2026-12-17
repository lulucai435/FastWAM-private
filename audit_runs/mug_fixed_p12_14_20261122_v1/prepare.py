import json,shutil,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent/'mug_similarity_onset_20261122_v1'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
assert not (ROOT/'MANIFEST.json').exists()
assert read(OLD/'jobs/COMPLETE.json')['status']=='complete'
for name in ['common.py','sr_adapter.py','budget_router.py','scene_state.py','runner.py','worker.sh','runtime_env.sh','launch_local.py']:
 t=(OLD/name).read_text().replace(str(OLD),str(ROOT)).replace('local_single_gpu_mug_similarity_onset','local_single_gpu_mug_fixed_p12_14')
 if name=='common.py':t=t.replace('predeclared_similarity_onset_window','fixed_plan12_through14')
 if name=='runner.py':t=t.replace("result['declared']==24", "result['declared']==4").replace('rollouts=24','rollouts=4')
 (ROOT/name).write_text(t)
script=ROOT/'robotwin_root/script';script.mkdir(parents=True,exist_ok=True)
for name in ['eval_policy.py','test_render.py']:shutil.copy2(OLD/'robotwin_root/script'/name,script/name)
for name in ['assets','description','envs','policy','task_config']:
 p=ROOT/'robotwin_root'/name
 if not p.exists():p.symlink_to((OLD/'robotwin_root'/name).resolve(),target_is_directory=True)
shutil.copy2(OLD/'SCHEDULES.json',ROOT/'SCHEDULES.json')
prior=read(OLD/'CASES.json')['tasks']['hanging_mug'];rows=[]
for scene in [1,2,8,9]:
 c=dict(next(c for c in prior if c['scene_id']==scene));c.pop('source_intervention',None)
 pair=ROOT/'pairs/hanging_mug'/f'{scene:04d}.json';pair.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(c['pair_path'],pair)
 c.update(case_id=len(rows),name='fixed_p12_14',start=11,width=3,window_plan_numbers1=[12,13,14],execution='new',pair_path=str(pair))
 if scene==2:
  old=next(x for x in prior if x['scene_id']==2 and x['start']==11 and x['width']==3)
  p=OLD/'runs/hanging_mug/search/episodes'/f"{old['case_id']:04d}.json"
  assert read(p)['success'] is True
  c.update(execution='reused',source_intervention=dict(path=str(p),sha256=sha(p)))
 rows.append(c)
write(ROOT/'CASES.json',dict(tasks={'hanging_mug':rows}))
write(ROOT/'SELECTION.json',dict(rule='All4scenes: plan12,13,14 use165; all other plans97',source='User-requested follow-up to scene2 rescue; fixed window across initial scenes',selected_after_scene2_result=True))
write(ROOT/'PROTOCOL.json',dict(experiment=ROOT.name,tasks=['hanging_mug'],phases=['interventions'],task_seed_starts={'hanging_mug':rows[0]['scene_seed']},maximum_rollouts=4,new_rollouts=3,reused_rollouts=1,policy='plans12-14=165,otherwise97',stopping='Run all3missing scenes regardless of outcomes; no window changes',interpretation='Selected failed development scenes; scene2 is the discovery case and is not independent confirmation. Remaining3 assess same-window transfer across initial scenes. No overall SR claim.'))
for name in ['jobs','results','cache']:(ROOT/name).mkdir(exist_ok=True)
print('PREPARED 3 new +1 reused; same plans12-14 on scenes1,2,8,9')
