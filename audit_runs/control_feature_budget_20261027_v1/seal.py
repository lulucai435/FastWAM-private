"""Pin shared immutable inputs and code, plus new heldout episodes and pilot sources."""
from experiment import *

assert not (ROOT/'MANIFEST.json').exists()
assert read(ROOT/'LOCAL_VALIDATION.json')['passed']
pins=dict(read(DYNAMIC/'MANIFEST.json')['files'])
def pin(p,h=None):
    p=Path(p);value=sha(p)
    assert h is None or h==value,p
    if str(p) in pins:assert pins[str(p)]==value,p
    pins[str(p)]=value
pin(DYNAMIC/'MANIFEST.json')
pin(DYNAMIC/'jobs/development/inputs/INPUTS.json')
for b in BUDGETS:
    d=DYNAMIC/f'jobs/development/budget_{b}';receipt=read(d/'COMPLETE.json');pin(d/'COMPLETE.json')
    pin(d/'sweep.npz',receipt['files']['sweep.npz'])
for e in read(ROOT/'COHORT.json')['episodes']:
    if e['split']=='test':
        for p in [e['parquet_path'],*e['video_paths']]:pin(p)
for s in read(ROOT/'REUSED_INPUTS.json'):pin(s['file'],s['observation_sha256'])
assets=read(BASE/'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']
for name in ('checkpoint','stats'):
    # Worker model loader independently checks these hashes before inference.
    pins[assets[name]]=assets[name+'_sha']
for p in [*ROOT.glob('*.py'),*ROOT.glob('*.json'),*ROOT.glob('*.sh'),*ROOT.glob('vendor/*'),ROOT/'jobs/pilot/plan.json']:
    if p.is_file():pin(p)
dump(ROOT/'MANIFEST.json',dict(files=pins))
print('SEALED',len(pins),'files',flush=True)
