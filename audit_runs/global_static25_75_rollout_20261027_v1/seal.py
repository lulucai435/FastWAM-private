from run_common import *

assert not (ROOT/'MANIFEST.json').exists()
assert read(ROOT/'LOCAL_VALIDATION.json')['passed']
pins={}
for path in (PARENT/'MANIFEST.json',PARENT/'recovery_v1/MANIFEST.json',PARENT/'recovery_v2/MANIFEST.json'):
    pins[str(path)]=sha(path)
for path in [*ROOT.glob('*.py'),*ROOT.glob('*.json'),*ROOT.glob('*.sh'),*ROOT.glob('jobs/*/plan.json'),ROOT/'robotwin_root/script/eval_policy.py']:
    pins[str(path)]=sha(path)
write(ROOT/'MANIFEST.json',dict(files=pins,parent=str(PARENT),expected_rollouts=480))
print('SEALED',len(pins),'extension files plus verified parent manifests')
