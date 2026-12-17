from trial import *

assert not (ROOT/'MANIFEST.json').exists()
assert read(ROOT/'LOCAL_VALIDATION.json')['passed']
pins=dict(read(INDICATORS/'MANIFEST.json')['files'])
def pin(p,h=None):
    p=Path(p);value=sha(p);assert h is None or h==value,p
    if str(p) in pins:assert pins[str(p)]==value,p
    pins[str(p)]=value
for p in [INDICATORS/'MANIFEST.json',GLOBAL/'prepare.py',GLOBAL/'common.py',GLOBAL/'MANIFEST.json',GLOBAL/'SCHEDULES.json',GLOBAL/'similarity.npy',BASE/'INPUTS.json']:
    pin(p)
for p,h in read(ROOT/'SCHEDULES.json')['calibration_receipts'].items():pin(p,h)
inputs=INDICATORS/'jobs/world/test/inputs'
receipt=read(inputs/'COMPLETE.json');assert receipt['manifest_sha256']==sha(INDICATORS/'MANIFEST.json')
pin(inputs/'COMPLETE.json')
for n,h in receipt['files'].items():pin(inputs/n,h)
for s in read(ROOT/'INPUTS.json'):
    pin(s['file'],s['observation_sha256'])
    folder=INDICATORS/'collected/world/test'/f"{s['id']:05d}"
    r=read(folder/'COMPLETE.json');assert r['manifest_sha256']==sha(INDICATORS/'MANIFEST.json') and r['input_sha256']==s['observation_sha256']
    pin(folder/'COMPLETE.json')
    for n,h in r['files'].items():pin(folder/n,h)
for p in [*ROOT.glob('*.py'),*ROOT.glob('*.json'),*ROOT.glob('*.npy'),*ROOT.glob('*.sh'),*ROOT.glob('jobs/*/plan.json')]:pin(p)
dump(ROOT/'MANIFEST.json',dict(files=pins))
print('SEALED',len(pins),'files',flush=True)
