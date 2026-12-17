#!/usr/bin/env bash
set -euo pipefail
AB_RECOVERY_ROOT=/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2
mkdir -p "$AB_RECOVERY_ROOT/recovery_v1/checks"
exec > "$AB_RECOVERY_ROOT/recovery_v1/checks/worker.log" 2>&1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$AB_RECOVERY_ROOT/recovery_v1"
/data/code/FastWAM/.venv/bin/python -c 'from recovery_revision import verify_recovery; print(verify_recovery(),flush=True)'
cd "$AB_RECOVERY_ROOT/reporting_recovery_v1"
/data/code/FastWAM/.venv/bin/python -m unittest -v test_reporting test_recovery
/data/code/FastWAM/.venv/bin/python aggregate.py --root "$AB_RECOVERY_ROOT"
/data/code/FastWAM/.venv/bin/python - <<'PY'
import json
from pathlib import Path
from recovery_revision import verify_recovery
root=Path.cwd().parent
record={'passed':True,'synthetic_reporting_tests':25,'recovery_code_sha':verify_recovery(),
        'real_environment_evidence':'debug_libero_resume/a3/RESULTS.json',
        'gpu_resume_still_to_verify':True}
(root/'recovery_v1/checks/PASSED.json').write_text(json.dumps(record,indent=2)+'\n')
PY
