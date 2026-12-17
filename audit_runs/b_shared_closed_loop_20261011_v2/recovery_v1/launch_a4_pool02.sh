#!/usr/bin/env bash
set -euo pipefail
AB_RECOVERY_ROOT=/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2
export PYTHONPATH="$AB_RECOVERY_ROOT/recovery_v1"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
/data/code/FastWAM/.venv/bin/python - <<'PY'
import hashlib,json
from pathlib import Path
from recovery_revision import verify_recovery
root=Path('/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2')
passed=json.loads((root/'recovery_v1/checks/PASSED.json').read_text())
assert passed['passed'] and passed['recovery_code_sha']==verify_recovery()
scope=root/'runs/standard/libero'
paths=set()
for p in scope.rglob('*.json'):
    if p.stem.isdigit() and p.parent.name=='standard' and 'episodes' in p.parts:
        row=json.loads(p.read_text())
        paths.update([p,p.with_suffix('.plans.jsonl'),Path(row['video_path'])])
paths.update((root/'pairs/standard/libero').rglob('*.json'))
snapshot={}
for p in sorted(paths):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
    stat=p.stat()
    snapshot[str(p.relative_to(root))]={'sha256':h.hexdigest(),'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}
out=root/'attempts/libero_pipeline_v2_a4_recovery1_pool02'
out.mkdir(parents=True,exist_ok=True)
with (out/'PROTECTED_BEFORE.json').open('x') as stream:json.dump(snapshot,stream,indent=2)
print('Protected prior LIBERO artifacts:',len(snapshot),flush=True)
PY
exec bash "$AB_RECOVERY_ROOT/recovery_v1/run_worker.sh" libero pipeline libero_pipeline_v2_a4_recovery1_pool02
