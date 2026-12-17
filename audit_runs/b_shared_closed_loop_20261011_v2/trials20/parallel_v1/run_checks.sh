#!/usr/bin/env bash
set -euo pipefail
AB_PARALLEL=/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2/trials20/parallel_v1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec > "$AB_PARALLEL/checks.log" 2>&1
cd "$AB_PARALLEL"
/data/code/FastWAM/.venv/bin/python -m unittest -v test_schedule
/data/code/FastWAM/.venv/bin/python - <<'PY'
import hashlib,json
from pathlib import Path
from schedule import ready
p=Path.cwd();manifest=p/'MANIFEST.json'
for name,sha in json.loads(manifest.read_text())['files'].items():assert hashlib.sha256((p/name).read_bytes()).hexdigest()==sha,name
root=p.parent/'pairs/standard/robotwin'
available=[t.name for t in root.iterdir() if t.is_dir() and ready(root.parent,t.name)]
assert available, 'No real canonical task groups ready'
record={'passed':True,'unit_checks':3,'real_canonical_ready_tasks':sorted(available),'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest()}
(p/'CHECKS_PASSED.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
PY
