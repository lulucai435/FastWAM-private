#!/usr/bin/env bash
set -euo pipefail
AB_T20=/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2/trials20
mkdir -p "$AB_T20/preparation"
exec > "$AB_T20/preparation/worker.log" 2>&1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
/data/code/FastWAM/.venv/bin/python "$AB_T20/prepare.py"
cd "$AB_T20/reporting"
/data/code/FastWAM/.venv/bin/python -m unittest -v test_reporting test_recovery
/data/code/FastWAM/.venv/bin/python aggregate.py --root "$AB_T20"
/data/code/FastWAM/.venv/bin/python - <<'PY'
import hashlib,json
from pathlib import Path
root=Path.cwd().parent
record={'passed':True,'synthetic_checks':28,
        'trial_budget_sha256':hashlib.sha256((root/'TRIAL_BUDGET.json').read_bytes()).hexdigest(),
        'adoption_sha256':hashlib.sha256((root/'ADOPTION_MANIFEST.json').read_bytes()).hexdigest(),
        'execution_manifest_sha256':hashlib.sha256((root/'ORCHESTRATION_MANIFEST.json').read_bytes()).hexdigest()}
(root/'PREPARATION_PASSED.json').write_text(json.dumps(record,indent=2)+'\n')
PY
