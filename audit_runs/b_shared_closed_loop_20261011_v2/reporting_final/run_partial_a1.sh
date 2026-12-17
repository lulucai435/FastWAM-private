#!/usr/bin/env bash
set -euo pipefail
AB_REPORT_ROOT=/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2
AB_REPORT_ATTEMPT="$AB_REPORT_ROOT/analysis_attempts/partial_a1"
mkdir -p "$AB_REPORT_ATTEMPT"
exec > "$AB_REPORT_ATTEMPT/worker.log" 2>&1
cd "$AB_REPORT_ROOT/reporting_final"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
date -Iseconds
/data/code/FastWAM/.venv/bin/python - <<'PY'
import hashlib,json
from pathlib import Path
root=Path.cwd()
for name,h in json.loads((root/'CHECKS_MANIFEST.json').read_text()).items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name
PY
/data/code/FastWAM/.venv/bin/python aggregate.py --root "$AB_REPORT_ROOT"
cp "$AB_REPORT_ROOT/results/COMPLETION.json" "$AB_REPORT_ATTEMPT/COMPLETION.json"
cp "$AB_REPORT_ROOT/results/REPORTING_MANIFEST.json" "$AB_REPORT_ATTEMPT/REPORTING_MANIFEST.json"
date -Iseconds
