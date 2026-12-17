"""Create one immutable audit harness snapshot; never overwrite a snapshot."""
import hashlib
import json
from pathlib import Path
import shutil
from prepare import sha,save

here=Path(__file__).resolve().parent
dest=here/'frozen_v2'
dest.mkdir(exist_ok=False)
names=['PROTOCOL.md','INPUTS.json','prepare.py','analysis.py','extract.py','finalize.py',
       'preflight.py','run.sh','test_audit.py']
files=[]
for name in names:
    shutil.copyfile(here/name,dest/name)
    files.append(dict(path=name,sha256=sha(dest/name)))
digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
save(dest/'MANIFEST.json',dict(files=files,content_sha256=digest))
print('Frozen harness:',digest)
