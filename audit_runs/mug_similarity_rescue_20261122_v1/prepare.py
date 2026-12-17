import json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
AUD=ROOT.parent
OLD=AUD/'first_plan_full120_20261120_v1'
RESCUE=AUD/'low97_rescue_20261112_v2'
def read(p):return json.loads(Path(p).read_text())
def write(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
assert not (ROOT/'MANIFEST.json').exists()
for name in ['budget_router.py','scene_state.py']:
 shutil.copy2(OLD/name,ROOT/name)
for name in ['runtime_env.sh','worker.sh','launch_local.py']:
 text=(OLD/name).read_text().replace(str(OLD),str(ROOT)).replace('local_single_gpu_first_plan_full120','local_single_gpu_mug_similarity_rescue')
 (ROOT/name).write_text(text)
script=ROOT/'robotwin_root/script';script.mkdir(parents=True,exist_ok=True)
for name in ['eval_policy.py','test_render.py']:
 text=(OLD/'robotwin_root/script'/name).read_text()
 text=text.replace("assert spec['kind'] == 'window' and spec['arm'] == 'window165'", "assert spec['kind'] in ('fixed', 'window')")
 (script/name).write_text(text)
for name in ['assets','description','envs','policy','task_config']:
 p=ROOT/'robotwin_root'/name
 if not p.exists():p.symlink_to((OLD/'robotwin_root'/name).resolve(),target_is_directory=True)
shutil.copy2(OLD/'SCHEDULES.json',ROOT/'SCHEDULES.json')
selected=[s for s in read(OLD/'CASES.json')['all_scenes'] if s['task']=='hanging_mug' and not s['source_fixed97_success']]
assert [s['scene_id'] for s in selected]==[1,2,8,9]
controls=[]
for i,s in enumerate(selected):
 p=ROOT/'pairs/hanging_mug'/f"{s['scene_id']:04d}.json";p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(s['pair_path'],p)
 s.update(case_id=i,phase='controls',kind='fixed',budget=97,name='fixed97',arm='fixed97',pair_path=str(p),execution='new')
 for key in ['start','width','window_plan_numbers1','source_intervention']:s.pop(key,None)
 controls.append(s)
write(ROOT/'CASES.json',dict(tasks={'hanging_mug':controls}))
write(ROOT/'PROTOCOL.json',dict(experiment=ROOT.name,tasks=['hanging_mug'],phases=['controls','scan','interventions'],task_seed_starts={'hanging_mug':controls[0]['scene_seed']},maximum_rollouts=24,
 selection=dict(metric='mean raw residual cosine, 30 layers x45 unique off-diagonal denoise pairs',exclude_first_plans=2,quantile=.2,
 valley='Earliest local minimum at or below bottom20% of plans3..N-1; fallback global minimum within plans3..N-1. Ties choose earlier.',
 ordinary='Nearest center with similarity >= median(plans3..N-1), nonoverlapping 3plan window; prefer same trajectory third; fallback other thirds; fallback highest similarity among disjoint centers.',
 arms=['valley_single','before_valley_single','ordinary_single','valley_three','ordinary_three'],three='center-1,center,center+1',
 interpretation='Offline retrospective diagnostic: full baseline trajectory and Full300 residuals required. Not a causal deployable gate. No outcome-based window changes.'),
 policy='97 everywhere except declared windows165',stopping='All20 interventions regardless of success; exclude scene if current fixed97 control does not reproduce historical failed trajectory; no substitution',
 pairing='Frozen scene/RNG/instruction; identical input+action hashes at every preintervention plan and identical input at intervention start',task_method_timeout_seconds=24000,phase_timeout_seconds=85000))
text=(RESCUE/'sr_adapter.py').read_text()
text=text.replace('episode_path, canonical_pair, load_episode)', 'episode_path, canonical_pair, load_episode, source_control)')
text=text.replace("restore_rng(existing['rollout_rng'])", "assert existing['episode_id'] == c['source_canonical_scene_id']\n    assert json.loads(json.dumps(setup_rng)) == existing['setup_rng']\n    assert json.loads(json.dumps(info)) == existing['episode_info']\n    restore_rng(existing['rollout_rng'])")
text=text.replace("model._sr_control97 = None", "model._sr_control97 = None\n    model._sr_historical97 = source_control(c)")
text=text.replace("save_input = spec['kind'] == 'fixed' or spec['start']-1 <= i <= spec['start']+spec['width']+1", "save_input = True")
needle="        gate, digest = warmed[prompt]\n        row = dict("
insert="""        if spec['kind'] == 'fixed':
            hist = policy._sr_historical97['plans']
            assert i < len(hist) and hist[i]['action_sha256'] == action_hash, f'Historical97 action mismatch at {i}'
        elif i == spec['start']:
            assert policy._sr_control97['plans'][i]['input_sha256'] == input_hash, 'Intervention start input mismatch'
        gate, digest = warmed[prompt]
        row = dict("""
assert needle in text;text=text.replace(needle,insert)
text=text.replace("    budgets = [p['budget'] for p in plans]", "    budgets = [p['budget'] for p in plans]\n    if c['kind'] == 'fixed':\n        assert bool(success) == model._sr_historical97['success']\n        assert len(plans) == len(model._sr_historical97['plans'])")
(ROOT/'sr_adapter.py').write_text(text)
for name in ['jobs','results','scan','cache']:(ROOT/name).mkdir(exist_ok=True)
print('Prepared 4 canonical failed controls; 20 intervention cases will be deterministically selected from baseline similarities.')
