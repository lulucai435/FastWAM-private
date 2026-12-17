import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
DEST = ROOT / 'frozen_v1'
DEST.mkdir(exist_ok=False)
files = []
for name in ('runtime.py', 'run_method.py', 'preflight.py', 'finalize.py', 'summarize.py',
             'run.sh', 'test_runtime.py', 'test_summarize.py', 'AUTHORIZATION.md', 'PROTOCOL.md',
             'MATCHED_INPUTS.json', 'TIMING_REUSED.json'):
    shutil.copyfile(ROOT / name, DEST / name)
    files.append(dict(path=name, sha256=hashlib.sha256((DEST / name).read_bytes()).hexdigest()))
digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
(DEST / 'MANIFEST.json').write_text(json.dumps(dict(files=files, content_sha256=digest), indent=2)+'\n')
print(digest)
