from run_common import *
import ast
import subprocess

assert not (RECOVERY/'MANIFEST.json').exists()
assert read(RECOVERY/'LOCAL_VALIDATION.json')['passed']
for p in RECOVERY.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
subprocess.run(['bash','-n',str(RECOVERY/'worker.sh')],check=True)
protocol=read(ROOT/'PROTOCOL.json');records={}
for shard in (0,2,3):
    for task in protocol['tasks'][shard::4]:
        for method in METHODS:
            for i in range(protocol['episodes_per_task_method']):
                row=load_episode(task,method,i)
                if row:records[str(episode_path(task,method,i))]=sha(episode_path(task,method,i))
write(RECOVERY/'ADOPTION.json',dict(completed_episodes=len(records),records=records,
    rule='Existing episode/pair/video hashes verified; keep all successes and failures; do not resample completed scenes'))
write(RECOVERY/'AMENDMENT.json',dict(parent_manifest_sha256=sha(ROOT/'MANIFEST.json'),
    affected_shards=[0,2,3],unaffected_running_job='pt-km3unhiq',
    reason='Original overlay made all expert-admission exceptions fatal; observed native grasp planner returns no pose on certain seeds',
    change='Only exact null move target assertion from envs/utils/action.py during expert admission is logged and skipped. Actual policy exceptions and all other errors remain fatal.',
    unchanged=['checkpoint','normalization','task identities','20 episodes per group','seeds','instructions','pairing','success predicate','step limits','ACS bank','risk predictor','budgets','timing'],
    preserve_completed_episodes=len(records),restart_semantics='New attempts only for terminal failed shards; resume incomplete episode using canonical paired scene',
    shard0_reason='Worker Deleted and abrupt log end; underlying platform reason unconfirmed'))
pins={str(ROOT/'MANIFEST.json'):sha(ROOT/'MANIFEST.json')}
for p in list(RECOVERY.glob('*.py'))+list(RECOVERY.glob('*.json'))+list(RECOVERY.glob('*.sh'))+list(RECOVERY.glob('jobs/*/plan.json'))+[RECOVERY/'robotwin_root/script/eval_policy.py']:
    pins[str(p)]=sha(p)
write(RECOVERY/'MANIFEST.json',dict(files=pins))
print('RECOVERY_SEALED',len(pins),'files;',len(records),'verified episodes adopted',flush=True)
