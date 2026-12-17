import json,hashlib,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
AUD=ROOT.parent
BASE=AUD/'action_residual_acs_20261019_v1'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.{os.getpid()}.tmp')
 t.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(p)
def verify():
 for p,h in read(ROOT/'MANIFEST.json')['files'].items():assert sha(p)==h,p
