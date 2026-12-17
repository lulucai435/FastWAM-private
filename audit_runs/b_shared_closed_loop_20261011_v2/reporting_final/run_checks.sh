#!/usr/bin/env bash
set -euo pipefail
AB_REPORT_ROOT=/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2
mkdir -p "$AB_REPORT_ROOT/report_checks_final"
exec > "$AB_REPORT_ROOT/report_checks_final/worker.log" 2>&1
cd "$AB_REPORT_ROOT/reporting_final"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
/data/code/FastWAM/.venv/bin/python - <<'PY'
import hashlib,json
from pathlib import Path
root=Path.cwd()
m=json.loads((root/'CHECKS_MANIFEST.json').read_text())
for name,h in m.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name
PY
timeout --signal=TERM --kill-after=10s 600 /data/code/FastWAM/.venv/bin/python -m unittest -v test_reporting test_recovery
/data/code/FastWAM/.venv/bin/python aggregate.py --root "$AB_REPORT_ROOT"
/data/code/FastWAM/.venv/bin/python - <<'PY'
import json
from pathlib import Path
root=Path.cwd().parent
(root/'report_checks_final/CHECKS_PASSED.json').write_text(json.dumps({'passed':True,'tests':22,'synthetic_unit_checks_only':True,'inference_or_rollout_evidence':False})+'\n')
PY
