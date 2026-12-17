from run_common import *

assert not (ROOT/'MANIFEST.json').exists()
assert read(ROOT/'LOCAL_VALIDATION.json')['passed']
old=ROOT.parent/'global_static25_75_rollout_20261027_v1'
deps=[PARENT/'MANIFEST.json',*[PARENT/f'recovery_v{i}/MANIFEST.json' for i in (1,2,3)],old/'MANIFEST.json']
pins={str(p):sha(p) for p in deps}
for p in [*ROOT.glob('*.py'),*ROOT.glob('*.json'),*ROOT.glob('*.sh'),*ROOT.glob('jobs/*/plan.json'),ROOT/'robotwin_root/script/eval_policy.py']:
    pins[str(p)]=sha(p)
write(ROOT/'MANIFEST.json',dict(files=pins,dependency_manifests=[str(p) for p in deps],expected_rollouts=240))
print('SEALED',len(pins),'local and manifest files',flush=True)
