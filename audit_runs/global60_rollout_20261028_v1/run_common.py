"""Fixed-budget extension with read-only canonical scenes from the original trial."""
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/'global_dynamic_rollout_20261026_v1'
DYNAMIC=ROOT.parent/'global_dynamic_cache_20261025_v1'
BASE=ROOT.parent/'action_residual_acs_20261019_v1'
SMOKE=ROOT.parent/'next_wam_20261022_v1'
METHODS=('global60_cg',)
COMPARISON_METHODS=('full_cg','global50_cg',*METHODS)

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def verify():
    manifest=read(ROOT/'MANIFEST.json');pins=dict(manifest['files'])
    for path in manifest['dependency_manifests']:
        for p,h in read(path)['files'].items():
            assert p not in pins or pins[p]==h,p
            pins[p]=h
    for p,h in pins.items():assert sha(p)==h,p
    print('MANIFEST_VERIFIED',len(pins),flush=True)

def fixed_budget(method):
    assert method in METHODS,method
    return 60
def fixed_schedule(method,plans):
    b=fixed_budget(method);p=plans[str(b)];mask=p['mask']
    assert len(mask)==10 and all(len(row)==30 for row in mask)
    assert not any(mask[0]) and not any(mask[1][:3])
    assert sum(map(sum,mask))==p['skipped']=={60:162}[b]
    return mask
def pair_path(task,index):return PARENT/'pairs'/task/f'{index:04d}.json'
def canonical_pair(task,index):
    p=pair_path(task,index)
    assert p.exists(),f'Missing canonical scene: {p}; never generate a replacement'
    r=read(p)
    assert r['manifest_sha256']==sha(PARENT/'MANIFEST.json') and r['episode_id']==index
    if 'admission_recovery_sha256' in r:
        assert r['admission_recovery_sha256'] in {sha(PARENT/f'recovery_v{v}/MANIFEST.json') for v in (1,2,3)}
    if 'admission_amendment_sha256' in r:
        assert r['admission_amendment_sha256']==sha(PARENT/'recovery_v3/MANIFEST.json')
        assert r['pairing_base_manifest_sha256']==sha(PARENT/'recovery_v2/MANIFEST.json')
    return r
def episode_path(task,method,index):
    assert method in COMPARISON_METHODS,method
    root=ROOT if method in METHODS else PARENT
    return root/'runs'/task/method/'episodes'/f'{index:04d}.json'
def load_episode(task,method,index):
    p=episode_path(task,method,index)
    if not p.exists():return None
    r=read(p);root=ROOT if method in METHODS else PARENT
    assert r['manifest_sha256']==sha(root/'MANIFEST.json')
    if method in METHODS:
        assert r['parent_manifest_sha256']==sha(PARENT/'MANIFEST.json')
        b=fixed_budget(method)
        assert all(v['budget']==b and v['layer_calls']=={60:138}[b] for v in r['plans'])
    elif 'recovery_manifest_sha256' in r:
        assert r['recovery_manifest_sha256'] in {sha(PARENT/f'recovery_v{v}/MANIFEST.json') for v in (1,2,3)}
    assert (r['task'],r['method'],r['episode_id'])==(task,method,index)
    assert r['replans']>0 and r['steps']>0 and isinstance(r['success'],bool)
    assert len(r['plans'])==r['replans']
    assert Path(r['pair_path'])==pair_path(task,index)
    pair=canonical_pair(task,index)
    assert r['scene_seed']==pair['scene_seed']
    assert sha(r['pair_path'])==r['pair_sha256']
    assert sha(r['video_path'])==r['video_sha256']
    return r
