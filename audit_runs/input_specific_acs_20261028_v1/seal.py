from trial import *

assert not (ROOT/'MANIFEST.json').exists()
assert read(ROOT/'LOCAL_VALIDATION.json')['passed']
parent=AUDIT/'task_specific_acs_20261028_v1'
pins=dict(read(parent/'MANIFEST.json')['files'])
def pin(p):
    p=Path(p);h=sha(p)
    assert str(p) not in pins or pins[str(p)]==h,p
    pins[str(p)]=h
for p in [parent/'MANIFEST.json',BASE/'diagnostics.py',BASE/'runtime.py',GLOBAL/'prepare.py',GLOBAL/'common.py']:pin(p)
for p in [*ROOT.glob('*.py'),*ROOT.glob('*.json'),*ROOT.glob('*.sh'),*ROOT.glob('jobs/*/plan.json')]:pin(p)
dump(ROOT/'MANIFEST.json',dict(files=pins,privileged_offline=True,not_action_rmse_oracle=True))
print('SEALED',len(pins),'files',flush=True)
