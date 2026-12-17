"""Isolated retry provenance; original evaluation source remains unchanged."""
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent
SOURCE=PARENT.parent/'static_rollout_resume_20261028_v2'
CANONICAL=PARENT.parent/'global_dynamic_rollout_20261026_v1'

def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def verify():
    for path,value in read(ROOT/'MANIFEST.json')['files'].items():assert sha(path)==value,path
    print('RETRY_MANIFEST_VERIFIED',flush=True)
