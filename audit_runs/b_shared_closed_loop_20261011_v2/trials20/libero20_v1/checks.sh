#!/usr/bin/env bash
set -euo pipefail
AB_LIB20=/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2/trials20/libero20_v1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec > "$AB_LIB20/checks.log" 2>&1
cd "$AB_LIB20"
/data/code/FastWAM/.venv/bin/python -m unittest -v test_launch
/data/code/FastWAM/.venv/bin/python audit_inputs.py
/data/code/FastWAM/.venv/bin/python - <<'PY'
import hashlib,json
from pathlib import Path
p=Path.cwd()
audit=json.loads((p/'INPUT_AUDIT.json').read_text());assert audit['passed']
(p/'CHECKS_PASSED.json').write_text(json.dumps({'passed':True,'synthetic_unit_tests':5,
    'manifest_sha256':hashlib.sha256((p/'MANIFEST.json').read_bytes()).hexdigest(),
    'input_audit_sha256':hashlib.sha256((p/'INPUT_AUDIT.json').read_bytes()).hexdigest(),
    'gpu_execution_deferred':True},indent=2)+'\n')
PY
