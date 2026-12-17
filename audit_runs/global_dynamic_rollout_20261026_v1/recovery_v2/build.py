import ast
import json
from pathlib import Path
R=Path(__file__).resolve().parent;ROOT=R.parent;OLD=ROOT/'recovery_v1'
def replace(s,a,b,n=1):
    assert s.count(a)==n,(a,s.count(a));return s.replace(a,b)
def save(name,s):
    p=R/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
    if p.suffix=='.py':ast.parse(s)
assert not (R/'MANIFEST.json').exists()
s=(OLD/'run_common.py').read_text()
s=replace(s,"(ROOT/'MANIFEST.json',RECOVERY/'MANIFEST.json')", "(ROOT/'MANIFEST.json',ROOT/'recovery_v1/MANIFEST.json',RECOVERY/'MANIFEST.json')")
s=replace(s,"assert r['recovery_manifest_sha256']==sha(RECOVERY/'MANIFEST.json')", "assert r['recovery_manifest_sha256'] in {sha(ROOT/'recovery_v1/MANIFEST.json'),sha(RECOVERY/'MANIFEST.json')}")
save('run_common.py',s)
s=(OLD/'sr_adapter.py').read_text()
s=replace(s,'    obs=env.get_obs()', "    from scene_state import restore_native_state\n    model._sr_scene_state=restore_native_state(os.environ['SR_TASK'],env,info)\n    obs=env.get_obs()")
s=replace(s,"failure_reason='' if success else 'native_step_limit',", "scene_state_restoration=model._sr_scene_state,\n        failure_reason='' if success else 'native_step_limit',")
save('sr_adapter.py',s)
for name in ('admission.py','run_shard.py','analyze.py','status.py'):
    save(name,(OLD/name).read_text())
save('robotwin_root/script/eval_policy.py',(OLD/'robotwin_root/script/eval_policy.py').read_text())
for name in ('assets','envs','description','policy','task_config'):
    p=R/'robotwin_root'/name
    if not p.exists():p.symlink_to(ROOT/'robotwin_root'/name,target_is_directory=True)
for old in (ROOT/'robotwin_root/script').iterdir():
    if old.is_file() and old.name!='eval_policy.py':
        p=R/'robotwin_root/script'/old.name
        if not p.exists():p.symlink_to(old)
s=(OLD/'worker.sh').read_text();s=replace(s,f'ROLLOUT_ROOT={OLD}',f'ROLLOUT_ROOT={R}');save('worker.sh',s)
s=(OLD/'submit.py').read_text();s=replace(s,'choices=(0,2,3)','choices=(2,)');save('submit.py',s)
p=json.loads((OLD/'jobs/2/plan.json').read_text())
p.update(name='fastwam-global-rollout-scene-state-s2-20261027-v2',parent_job='pt-5lh2itgh',
    command=f'timeout --signal=TERM --kill-after=60s 43200 bash {R}/worker.sh 2',
    scope='Resume open_laptop and put_bottles_dustbin; restore native laptop arm_tag before success checking; same frozen model and paired scenes')
save('jobs/2/plan.json',json.dumps(p,indent=2,ensure_ascii=False)+'\n')
print('SCENE_STATE_OVERLAY_BUILT')
