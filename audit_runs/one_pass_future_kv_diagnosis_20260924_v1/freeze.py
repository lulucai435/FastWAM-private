import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
DEST = ROOT / 'frozen_v1'
DEST.mkdir(exist_ok=False)
files = []
for name in ('diagnostic_core.py', 'run_diagnosis.py', 'test_diagnostic_core.py',
             'preflight.py', 'run.sh', 'DIAGNOSIS_PLAN.md', 'AUTHORIZATION.md'):
    shutil.copyfile(ROOT / name, DEST / name)
    files.append(dict(path=name, sha256=hashlib.sha256((DEST / name).read_bytes()).hexdigest()))
digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
(DEST / 'MANIFEST.json').write_text(json.dumps(dict(files=files, content_sha256=digest), indent=2) + '\n')
print(json.dumps(dict(files=len(files), content_sha256=digest)))
