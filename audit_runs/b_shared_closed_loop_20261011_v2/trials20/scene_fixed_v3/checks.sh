#!/usr/bin/env bash
set -euo pipefail
AB_FIX=/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2/trials20/scene_fixed_v3
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec > "$AB_FIX/checks.log" 2>&1
cd "$AB_FIX"
/data/code/FastWAM/.venv/bin/python -m unittest -v test_fix
/data/code/FastWAM/.venv/bin/python prepare.py
/data/code/FastWAM/.venv/bin/python - <<'PY'
import hashlib,json
from pathlib import Path
p=Path.cwd();h=lambda f:hashlib.sha256((p/f).read_bytes()).hexdigest()
(p/'PREPARED.json').write_text(json.dumps({'passed':True,'manifest_sha256':h('MANIFEST.json'),'adoption_sha256':h('ADOPTION.json'),'tests':3},indent=2)+'\n')
PY
