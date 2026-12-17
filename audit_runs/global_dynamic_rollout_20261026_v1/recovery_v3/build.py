"""Versioned amendment: native expert rejected a scene before indexing an empty grasp."""
import ast
import json
from pathlib import Path

R=Path(__file__).resolve().parent;ROOT=R.parent;OLD=ROOT/'recovery_v2'
assert not (R/'MANIFEST.json').exists()
def change(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)
def save(name,s):
    p=R/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
    if p.suffix=='.py':ast.parse(s)
s=(OLD/'run_common.py').read_text()
s=change(s,"(ROOT/'MANIFEST.json',ROOT/'recovery_v1/MANIFEST.json',RECOVERY/'MANIFEST.json')",
    "(ROOT/'MANIFEST.json',ROOT/'recovery_v1/MANIFEST.json',ROOT/'recovery_v2/MANIFEST.json',RECOVERY/'MANIFEST.json')")
s=change(s,"{sha(ROOT/'recovery_v1/MANIFEST.json'),sha(RECOVERY/'MANIFEST.json')}",
    "{sha(ROOT/'recovery_v1/MANIFEST.json'),sha(ROOT/'recovery_v2/MANIFEST.json'),sha(RECOVERY/'MANIFEST.json')}")
s=change(s,"    assert sha(r['pair_path'])==r['pair_sha256']", "    pair=read(r['pair_path'])\n    if 'admission_amendment_sha256' in pair:\n        assert pair['admission_amendment_sha256']==sha(RECOVERY/'MANIFEST.json')\n        assert pair['pairing_base_manifest_sha256']==sha(ROOT/'recovery_v2/MANIFEST.json')\n    assert sha(r['pair_path'])==r['pair_sha256']")
save('run_common.py',s)
s=(OLD/'sr_adapter.py').read_text()
s=change(s,"admission_recovery_sha256=sha(RECOVERY/'MANIFEST.json'),episode_id=index", "pairing_base_manifest_sha256=sha(ROOT/'recovery_v2/MANIFEST.json'),admission_amendment_sha256=sha(RECOVERY/'MANIFEST.json'),episode_id=index")
save('sr_adapter.py',s)
for name in ('scene_state.py','run_shard.py','analyze.py','status.py','submit.py'):
    save(name,(OLD/name).read_text())
save('robotwin_root/script/eval_policy.py',(OLD/'robotwin_root/script/eval_policy.py').read_text())
for p in (OLD/'robotwin_root').iterdir():
    if p.name!='script':(R/'robotwin_root'/p.name).symlink_to(p.resolve(),target_is_directory=True)
for p in (OLD/'robotwin_root/script').iterdir():
    if p.is_file() and p.name!='eval_policy.py':(R/'robotwin_root/script'/p.name).symlink_to(p.resolve())
save('worker.sh',change((OLD/'worker.sh').read_text(),f'ROLLOUT_ROOT={OLD}',f'ROLLOUT_ROOT={R}'))
plan=json.loads((OLD/'jobs/2/plan.json').read_text())
plan.update(name='fastwam-global-rollout-dustbin-s2-20261027-v3',parent_job='pt-xnhexh6y',
    command=f'timeout --signal=TERM --kill-after=60s 43200 bash {R}/worker.sh 2',
    scope='Resume remaining80 dustbin rollouts; reject only native failed-expert-plan empty grasp before policy execution')
save('jobs/2/plan.json',json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
print('DUSTBIN_EXPERT_RECOVERY_PREPARED')
