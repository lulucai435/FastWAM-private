import ast
import importlib.util
import subprocess
from pathlib import Path
from run_common import ROOT,RECOVERY,read,write,sha

assert not (RECOVERY/'MANIFEST.json').exists()
assert read(RECOVERY/'LOCAL_VALIDATION.json')['passed']
spec=importlib.util.spec_from_file_location('prior_common',ROOT/'recovery_v1/run_common.py')
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
records={}
for task in read(ROOT/'PROTOCOL.json')['tasks'][2::4]:
    for method in prior.METHODS:
        for i in range(20):
            if prior.load_episode(task,method,i):
                p=prior.episode_path(task,method,i);records[str(p)]=sha(p)
write(RECOVERY/'ADOPTION.json',dict(episodes=len(records),files=records))
write(RECOVERY/'AMENDMENT.json',dict(
    reason='open_laptop.check_success depends on arm_tag, normally set by play_once; canonical replay skips expert and omitted this attribute',
    fix='Restore exactly native play_once first three statements after scene setup; verify derived arm matches canonical episode_info before any model action',
    unchanged=['frozen policy','ACS tables','risk predictor','paired initial scenes and instructions','step limit','success predicate'],
    retain_prior_episodes=len(records),remaining_tasks=['open_laptop','put_bottles_dustbin']))
files={str(ROOT/'MANIFEST.json'):sha(ROOT/'MANIFEST.json'),str(ROOT/'recovery_v1/MANIFEST.json'):sha(ROOT/'recovery_v1/MANIFEST.json')}
for p in list(RECOVERY.glob('*.py'))+list(RECOVERY.glob('*.json'))+list(RECOVERY.glob('*.sh'))+list(RECOVERY.glob('jobs/*/plan.json'))+[RECOVERY/'robotwin_root/script/eval_policy.py']:
    if p.suffix=='.py':ast.parse(p.read_text(),filename=str(p))
    files[str(p)]=sha(p)
subprocess.run(['bash','-n',str(RECOVERY/'worker.sh')],check=True)
write(RECOVERY/'MANIFEST.json',dict(files=files))
print('SCENE_STATE_RECOVERY_SEALED',len(files),'files;',len(records),'verified episodes retained',flush=True)
