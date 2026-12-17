"""Run-specific provenance, immutable episode checkpoints, and paired scenes."""
import hashlib
import json
import os
from pathlib import Path

RECOVERY=Path(__file__).resolve().parent
ROOT=RECOVERY.parent
DYNAMIC=ROOT.parent/'global_dynamic_cache_20261025_v1'
BASE=ROOT.parent/'action_residual_acs_20261019_v1'
SMOKE=ROOT.parent/'next_wam_20261022_v1'
METHODS=('full_cg','global50_cg','dynamic_005','dynamic_003')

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
    for manifest in (ROOT/'MANIFEST.json',ROOT/'recovery_v1/MANIFEST.json',ROOT/'recovery_v2/MANIFEST.json',RECOVERY/'MANIFEST.json'):
        for p,h in read(manifest)['files'].items():assert sha(p)==h,p
def episode_path(task,method,index):return ROOT/'runs'/task/method/'episodes'/f'{index:04d}.json'
def load_episode(task,method,index):
    p=episode_path(task,method,index)
    if not p.exists():return None
    r=read(p)
    assert r['manifest_sha256']==sha(ROOT/'MANIFEST.json')
    if 'recovery_manifest_sha256' in r:
        assert r['recovery_manifest_sha256'] in {sha(ROOT/'recovery_v1/MANIFEST.json'),sha(ROOT/'recovery_v2/MANIFEST.json'),sha(RECOVERY/'MANIFEST.json')}
    assert (r['task'],r['method'],r['episode_id'])==(task,method,index)
    assert r['replans']>0 and r['steps']>0 and isinstance(r['success'],bool)
    assert len(r['plans'])==r['replans']
    pair=read(r['pair_path'])
    if 'admission_amendment_sha256' in pair:
        assert pair['admission_amendment_sha256']==sha(RECOVERY/'MANIFEST.json')
        assert pair['pairing_base_manifest_sha256']==sha(ROOT/'recovery_v2/MANIFEST.json')
    assert sha(r['pair_path'])==r['pair_sha256']
    assert sha(r['video_path'])==r['video_sha256']
    return r
