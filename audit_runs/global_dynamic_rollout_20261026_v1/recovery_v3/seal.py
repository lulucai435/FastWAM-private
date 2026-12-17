import ast
import importlib.util
import subprocess
from run_common import ROOT,RECOVERY,read,write,sha

assert not (RECOVERY/'MANIFEST.json').exists()
assert read(RECOVERY/'LOCAL_VALIDATION.json')['passed']
spec=importlib.util.spec_from_file_location('previous_common',ROOT/'recovery_v2/run_common.py')
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
records={}
for task in read(ROOT/'PROTOCOL.json')['tasks']:
    for method in prior.METHODS:
        for i in range(20):
            if prior.load_episode(task,method,i):
                p=prior.episode_path(task,method,i);records[str(p)]=sha(p)
write(RECOVERY/'ADOPTION.json',dict(episodes=len(records),files=records))
write(RECOVERY/'AMENDMENT.json',dict(
    reason='put_bottles_dustbin expert play_once indexes grasp actions after native planner set plan_success=False and grasp_actor returned(None,[])',
    fix='In expert admission only, recognize this precise native traceback, source expression, failed-plan flag and empty grasp tuple; log rejected seed and continue bounded expert scene selection',
    unchanged=['model','ACS bank','risk predictor','native success predicate','step limits','accepted paired scenes','all policy failure counting'],
    retained_episodes=len(records),remaining_task='put_bottles_dustbin',
    new_pair_provenance='pairing_base_manifest_sha256 pins v2 runtime; admission_amendment_sha256 pins v3 rejection amendment. Existing pair files unchanged. Optional new fields allow active immutable Global75 replay to continue.',
    compatibility='Final v3 verifier validates the amendment hash; existing fixed-arm records retain the full canonical pair hash'))
files={}
for p in (ROOT/'MANIFEST.json',ROOT/'recovery_v1/MANIFEST.json',ROOT/'recovery_v2/MANIFEST.json'):
    files[str(p)]=sha(p)
for p in [*RECOVERY.glob('*.py'),*RECOVERY.glob('*.json'),*RECOVERY.glob('*.sh'),*RECOVERY.glob('jobs/*/plan.json'),RECOVERY/'robotwin_root/script/eval_policy.py']:
    if p.suffix=='.py':ast.parse(p.read_text())
    files[str(p)]=sha(p)
subprocess.run(['bash','-n',str(RECOVERY/'worker.sh')],check=True)
write(RECOVERY/'MANIFEST.json',dict(files=files))
print('DUSTBIN_RECOVERY_SEALED',len(records),'verified episodes retained',flush=True)
